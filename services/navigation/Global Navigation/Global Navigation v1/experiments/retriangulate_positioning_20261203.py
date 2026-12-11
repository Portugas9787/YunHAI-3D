"""Augment a completed joint-PCG model with native fixed-pose triangulation.

Use --prepare-only to copy the frozen raw matching DB, then run the native work
in a separate Windows process with --run-only while monitoring available RAM.
No BA, pose registration, smoothing, or runtime publication occurs. All declared
manifest rows remain (17-source control or 16-source holdout).
Complete model checkpoints allow --run-only --resume.
The matching graph requires GB-scale memory; there is no hard RAM/time limit
inside this script. Native triangulation uses bounded transitivity and trials.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from position_all_videos_20261203 import (STAGE,CANDIDATES,DEFAULT_OUTPUT,digest,save_json,
    verify_raw_sources,require_no_sqlite_sidecar,summarize_model)
from refine_positioning_20261203 import load_checkpoint,filter_geometry,under_supported_views

DEFAULT_INPUT = CANDIDATES/'global_pcg_joint'
DEFAULT_RETRIANGULATION = CANDIDATES/'global_retriangulated'


def triangulation_options():
    options = pc.IncrementalTriangulatorOptions()
    options.max_transitivity = 1
    options.complete_max_transitivity = 5
    options.create_max_angle_error = 2.
    options.continue_max_angle_error = 2.
    # Native incremental defaults are stricter than GLOMAP's 15px completion.
    options.merge_max_reproj_error = 4.
    options.complete_max_reproj_error = 4.
    options.re_max_angle_error = 5.
    options.re_min_ratio = .2
    options.re_max_trials = 1
    options.min_angle = 1.
    options.ignore_two_view_tracks = True
    options.random_seed = 71
    if not options.check():
        raise ValueError('Invalid native triangulation options')
    return options


def augment_geometry(rec, graph, options, *, checkpoint=None, start_index=0, checkpoint_every=1000):
    """Only native IncrementalTriangulator calls; no hidden bundle adjustment."""
    image_ids = sorted(rec.reg_image_ids())
    if not 0<=start_index<=len(image_ids) or checkpoint_every<1:
        raise ValueError('Invalid checkpoint index/cadence')
    manager = pc.ObservationManager(rec,graph)
    triangulator = pc.IncrementalTriangulator(graph,rec,manager)
    counts = dict(triangulated_observations=0,processed_images=start_index)
    for index in range(start_index,len(image_ids)):
        counts['triangulated_observations'] += triangulator.triangulate_image(options,image_ids[index])
        counts['processed_images'] = index+1
        if checkpoint and (index+1)%checkpoint_every==0:
            checkpoint('triangulating',index+1,dict(counts))
    if checkpoint:
        checkpoint('triangulated',len(image_ids),dict(counts))
    for stage,method in (('retriangulated',triangulator.retriangulate),
                         ('completed',triangulator.complete_all_tracks),
                         ('merged',triangulator.merge_all_tracks)):
        counts[stage+'_observations'] = method(options)
        if checkpoint:
            checkpoint(stage,len(image_ids),dict(counts))
    return counts


def pose_state(rec):
    return {ident:rec.image(ident).cam_from_world().matrix().copy() for ident in rec.reg_image_ids()}


def verify_fixed_geometry(rec, poses, cameras):
    if set(rec.reg_image_ids())!=set(poses):
        raise ValueError('Triangulation changed the registered camera set')
    for ident,pose in poses.items():
        if not np.array_equal(rec.image(ident).cam_from_world().matrix(),pose):
            raise ValueError(f'Triangulation changed camera pose {ident}')
    if set(rec.cameras)!=set(cameras):
        raise ValueError('Triangulation changed the camera set')
    for ident,params in cameras.items():
        if not np.array_equal(rec.camera(ident).params,params):
            raise ValueError(f'Triangulation changed calibration {ident}')


def prepare(candidate, stage, mapping_checkpoint, output):
    candidate,stage,mapping_checkpoint,output = (Path(p).resolve() for p in (candidate,stage,mapping_checkpoint,output))
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (candidate,stage,mapping_checkpoint)):
        raise ValueError('Output must be independent of every input')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output already exists; use --run-only after preparation')
    rec,records,report,_ = load_checkpoint(candidate)
    if report['phase']!='joint_complete':
        raise ValueError('This stage requires a completed joint-PCG checkpoint')
    del rec
    frozen = json.loads((mapping_checkpoint/'prepared.json').read_text(encoding='utf-8'))
    if frozen['manifest_hash']!=report['manifest_hash']:
        raise ValueError('Joint checkpoint and frozen matching source disagree')
    print('[prepare] Verifying frozen source hashes',flush=True)
    hashes = verify_raw_sources(stage,frozen)
    for name in ('frames.csv','sources.csv'):
        if digest(candidate/name)!=hashes[name]:
            raise ValueError('Joint checkpoint does not retain the original full manifests')
    require_no_sqlite_sidecar(stage/'database.db')
    output.mkdir(parents=True)
    print('[prepare] Copying matching DB as a standalone file',flush=True)
    temporary = output/'database.copying.db'
    shutil.copyfile(stage/'database.db',temporary)
    if digest(temporary)!=hashes['database.db']:
        raise ValueError('Copied database checksum disagrees with frozen raw source')
    temporary.replace(output/'database.db')
    for name in ('frames.csv','sources.csv'):
        shutil.copy2(candidate/name,output/name)
    save_json(output/'prepared.json',dict(manifest_hash=report['manifest_hash'],sampled=len(records),
              source_file_sha256=frozen['source_file_sha256'],
              input_completion_sha256=digest(candidate/'refinement.json'),
              database_sha256=hashes['database.db'],
              candidate=str(candidate),phase='prepared',runtime_published=False))
    print(f'[prepare] Ready: {output}',flush=True)


def run(candidate, stage, output, *, resume=False, checkpoint_every=1000):
    candidate,stage,output = (Path(p).resolve() for p in (candidate,stage,output))
    if (output/'retriangulation.json').exists():
        raise ValueError('Retriangulation is already complete; refusing overwrite')
    prepared = json.loads((output/'prepared.json').read_text(encoding='utf-8'))
    if digest(candidate/'refinement.json')!=prepared['input_completion_sha256']:
        raise ValueError('Input joint checkpoint changed since preparation')
    rec,records,source_report,input_hashes = load_checkpoint(candidate)
    if source_report['phase']!='joint_complete' or source_report['manifest_hash']!=prepared['manifest_hash']:
        raise ValueError('Expected the prepared complete joint checkpoint')
    verify_raw_sources(stage,prepared)
    for name in ('frames.csv','sources.csv'):
        if digest(output/name)!=digest(candidate/name):
            raise ValueError('Prepared full manifest changed')
    poses = pose_state(rec)
    cameras = {ident:camera.params.copy() for ident,camera in rec.cameras.items()}
    support_before = {im.name:int(im.num_points3D) for im in rec.images.values() if im.has_pose}
    points_before = rec.num_points3D()
    progress_path = output/'progress.json'
    progress = json.loads(progress_path.read_text(encoding='utf-8')) if progress_path.exists() else None
    if progress and not resume:
        raise ValueError('Incomplete prior work exists; use --resume explicitly')
    database_hash = prepared['database_sha256']
    start_index = 0
    if resume:
        if not progress:
            raise ValueError('No saved checkpoint to resume')
        if progress['manifest_hash']!=prepared['manifest_hash']:
            raise ValueError('Progress checkpoint has a different manifest')
        saved = output/progress['checkpoint']
        if not saved.resolve().is_relative_to((output/'checkpoints').resolve()):
            raise ValueError('Invalid checkpoint path')
        for name,sha in progress['model_sha256'].items():
            if Path(name).name!=name or digest(saved/name)!=sha:
                raise ValueError('Incomplete or modified model checkpoint')
        rec.read(saved)
        verify_fixed_geometry(rec,poses,cameras)
        start_index = int(progress['next_image_index'])
        database_hash = progress['database_sha256']
    require_no_sqlite_sidecar(output/'database.db')
    if digest(output/'database.db')!=database_hash:
        raise ValueError('Prepared matching snapshot changed')
    options = triangulation_options()
    save_json(output/'provenance.json',dict(manifest_hash=prepared['manifest_hash'],
              source_file_sha256=input_hashes,source_database_sha256=prepared['database_sha256'],
              native_api='IncrementalTriangulator',native_options=options.todict(),
              bundle_adjustment_called=False,poses_fixed=True,intrinsics_fixed=True,
              input_sample_rows=len(records),resume=resume,checkpoint_every=checkpoint_every,
              runtime_published=False))
    started = time.monotonic()
    cache_options = pc.DatabaseCacheOptions()
    cache_options.min_num_matches = 15
    cache_options.image_names = {r['name'] for r in records}
    cache_options.load_all_images = True
    print('[retriangulate] Loading full verified correspondence graph; no BA',flush=True)
    database = pc.Database.open(output/'database.db')
    try:
        cache = pc.DatabaseCache.create(database,cache_options)
    finally:
        database.close()
    # Native load fills missing unregistered image records, preserving existing
    # poses, calibration, keypoint indices, and 2D-to-3D associations.
    rec.load(cache)
    verify_fixed_geometry(rec,poses,cameras)
    current_database_hash = digest(output/'database.db')
    filtered_before = filter_geometry(rec,.01)
    counter = int(progress['sequence']) if progress else 0

    def checkpoint(phase,next_index,counts):
        nonlocal counter
        counter += 1
        saved = output/'checkpoints'/f'{counter:04d}_{phase}'
        # An interrupted write may have left an uncommitted directory. Preserve
        # it for inspection and choose a fresh checkpoint name on resume.
        while saved.exists():
            counter += 1
            saved = output/'checkpoints'/f'{counter:04d}_{phase}'
        saved.mkdir(parents=True)
        verify_fixed_geometry(rec,poses,cameras)
        rec.write(saved)
        progress_tmp = output/'progress.pending.json'
        save_json(progress_tmp,dict(manifest_hash=prepared['manifest_hash'],sequence=counter,
                  checkpoint=saved.relative_to(output).as_posix(),phase=phase,
                  next_image_index=next_index,counts=counts,
                  database_sha256=current_database_hash,
                  model_sha256={p.name:digest(p) for p in saved.glob('*.bin')}))
        progress_tmp.replace(progress_path)
        print(f'[retriangulate] Saved {phase}: {next_index}/{len(poses)} views; {rec.num_points3D()} points',flush=True)

    counts = augment_geometry(rec,cache.correspondence_graph,options,checkpoint=checkpoint,
                              start_index=start_index,checkpoint_every=checkpoint_every)
    filtered_after = filter_geometry(rec,.01)
    rec.update_point_3d_errors()
    verify_fixed_geometry(rec,poses,cameras)
    final = output/'sparse/0'
    final.mkdir(parents=True)
    rec.write(final)
    report = summarize_model(rec,records)
    report.update(manifest_hash=prepared['manifest_hash'],phase='retriangulation_complete',
                  held_out_sources=source_report.get('held_out_sources',[]),
                  training_partition=source_report.get('training_partition'),
                  elapsed_s=time.monotonic()-started,input_points=points_before,
                  operation_counts=counts,filtered_before=filtered_before,filtered_after=filtered_after,
                  model_sha256={p.name:digest(p) for p in final.glob('*.bin')},
                  frames_sha256=digest(output/'frames.csv'),sources_sha256=digest(output/'sources.csv'),
                  intrinsics=next(iter(rec.cameras.values())).params.tolist(),
                  registered_views_with_fewer_than_3_points=under_supported_views(rec),
                  support_changes=[dict(name=name,before=count,after=int(rec.find_image_with_name(name).num_points3D))
                                   for name,count in support_before.items() if count<3],
                  poses_fixed=True,intrinsics_fixed=True,bundle_adjustment_done=False,
                  retriangulation_done=True,navigation_accepted=False,runtime_published=False)
    if any(digest(Path(path))!=sha for path,sha in input_hashes.items()):
        raise ValueError('Input joint checkpoint changed during triangulation')
    verify_raw_sources(stage,prepared)
    usable = report['numerically_valid'] and rec.num_points3D()>0
    if not usable:
        report['phase']='retriangulation_failed'
    save_json(output/('retriangulation.json' if usable else 'retriangulation_failed.json'),report)
    print(json.dumps({k:v for k,v in report.items() if k!='trajectory'},indent=2),flush=True)
    if not usable:
        raise RuntimeError('Triangulation produced invalid geometry; diagnostic model retained')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=DEFAULT_INPUT)
    parser.add_argument('--stage',type=Path,default=STAGE)
    parser.add_argument('--mapping-checkpoint',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--output',type=Path,default=DEFAULT_RETRIANGULATION)
    parser.add_argument('--checkpoint-every',type=int,default=1000)
    parser.add_argument('--resume',action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only',action='store_true')
    mode.add_argument('--run-only',action='store_true')
    args = parser.parse_args()
    if not args.run_only:
        prepare(args.input,args.stage,args.mapping_checkpoint,args.output)
    if not args.prepare_only:
        run(args.input,args.stage,args.output,resume=args.resume,checkpoint_every=args.checkpoint_every)


if __name__=='__main__':
    main()
