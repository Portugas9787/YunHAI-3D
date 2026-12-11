"""Re-register weak views against saved structure, without bundle adjustment.

Targets are every original joint-checkpoint view with fewer than 30 landmarks,
plus every unregistered manifest row. All targets are removed before creating
the mapper. Other camera poses, calibration, and surviving 3D coordinates stay
exactly fixed. Native PnP success is not a navigation accuracy certificate.
Use --prepare-only then --run-only in separate Windows processes. No real-time
map is published; the completion marker is reregistration.json, never solve.json.
"""
import argparse
from enum import Enum
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
from position_all_videos_20261203 import (STAGE, CANDIDATES, digest, save_json,
    verify_raw_sources, require_no_sqlite_sidecar, summarize_model)
from refine_positioning_20261203 import load_checkpoint, under_supported_views, has_retriangulated_structure

DEFAULT_INPUT = CANDIDATES/'global_retriangulated'
DEFAULT_SELECTION = CANDIDATES/'global_pcg_joint'
DEFAULT_OUTPUT = CANDIDATES/'global_reregistered'


def json_compatible(value):
    """Strict conversion of native options; never silently stringify objects."""
    if isinstance(value,(Enum,pc.ImageSelectionMethod)):
        return value.name
    if value is None or isinstance(value,(str,bool,int)):
        return value
    if isinstance(value,float):
        if not math.isfinite(value):
            raise TypeError('Non-finite option value is not valid JSON')
        return value
    if isinstance(value,dict):
        if any(not isinstance(key,str) for key in value):
            raise TypeError('Native option dictionary keys must be strings')
        return {key:json_compatible(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value,(set,frozenset)):
        converted = [json_compatible(item) for item in value]
        try:
            return sorted(converted)
        except TypeError:
            return sorted(converted,key=lambda item:json.dumps(item,sort_keys=True))
    raise TypeError(f'Unsupported native option type: {type(value).__name__}')


def write_provenance(output, prepared, options):
    save_json(Path(output)/'provenance.json',json_compatible(dict(prepared,
              pycolmap_version=pc.__version__,native_api='IncrementalMapper.register_next_image',
              native_options=options.todict(),bundle_adjustment_called=False,
              non_target_poses_fixed=True,intrinsics_fixed=True,
              surviving_point_coordinates_fixed=True,shared_calibration_verified=False,
              retriangulation_in_this_stage=False)))


def select_targets(selection_rec, records, support_threshold=30):
    if support_threshold < 1 or len({r['name'] for r in records}) != len(records):
        raise ValueError('Invalid support threshold or duplicate manifest rows')
    by_name = {im.name:im for im in selection_rec.images.values()}
    targets = []
    for row in records:
        image = by_name.get(row['name'])
        if image is None or not image.has_pose:
            targets.append(dict(name=row['name'], reason='unregistered', pre_support=None))
        elif image.num_points3D < support_threshold:
            targets.append(dict(name=row['name'], reason='low_support',
                                pre_support=int(image.num_points3D)))
    return targets


def registration_options(camera_ids):
    opts = pc.IncrementalMapperOptions()
    opts.constant_cameras = set(camera_ids)
    opts.abs_pose_refine_focal_length = False
    opts.abs_pose_refine_extra_params = False
    opts.abs_pose_min_num_inliers = 30
    opts.abs_pose_max_error = 4.
    opts.abs_pose_min_inlier_ratio = .25
    opts.fix_existing_frames = True
    opts.num_threads = 4
    opts.random_seed = 71
    if not opts.constant_cameras or not opts.check():
        raise ValueError('Invalid registration options or empty camera set')
    return opts


def view_state(image):
    return dict(support=int(image.num_points3D), registered=bool(image.has_pose),
                pose=image.cam_from_world().matrix().tolist() if image.has_pose else None,
                center=image.projection_center().tolist() if image.has_pose else None)


def point_state(rec):
    # Compact arrays avoid a separate Python object per saved 3D coordinate.
    ids = np.sort(np.fromiter(rec.points3D.keys(), dtype=np.uint64, count=rec.num_points3D()))
    xyz = np.empty((len(ids),3), dtype=np.float64)
    for index,ident in enumerate(ids):
        xyz[index] = rec.point3D(int(ident)).xyz
    return ids, xyz


def assert_surviving_points_unchanged(rec, state):
    original_ids, original_xyz = state
    ids, xyz = point_state(rec)
    indices = np.searchsorted(original_ids, ids)
    if np.any(indices >= len(original_ids)) or not np.array_equal(original_ids[indices],ids):
        raise ValueError('Re-registration unexpectedly created 3D points')
    if not np.array_equal(original_xyz[indices],xyz):
        raise ValueError('Re-registration moved existing 3D coordinates')


def reregister_targets(rec, cache, targets):
    """Native PnP only. No triangulation, local/global BA, or pose smoothing."""
    rec.load(cache)
    names = [target['name'] for target in targets]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate registration targets')
    images = {im.name:im for im in rec.images.values()}
    if any(name not in images for name in names):
        raise ValueError('Target is absent from the complete database cache')
    selected = set(names)
    fixed = {im.image_id:view_state(im) for im in rec.images.values() if im.name not in selected}
    cameras = {ident:camera.params.copy() for ident,camera in rec.cameras.items()}
    points = point_state(rec)
    options = registration_options(cameras)
    if any(camera.has_bogus_params(options.min_focal_length_ratio,
           options.max_focal_length_ratio, options.max_extra_param) for camera in rec.cameras.values()):
        raise ValueError('Invalid calibration could trigger native camera reset')
    before = {name:view_state(images[name]) for name in names}
    # Do this before BeginReconstruction so mapper registration counters and
    # its observation graph are initialized from the actual retained model.
    for name in names:
        image = images[name]
        if len(rec.frame(image.frame_id).image_ids) != 1:
            raise ValueError('This experiment requires one image per frame')
        if image.has_pose:
            rec.deregister_frame(image.frame_id)
    if rec.num_reg_images() < 3:
        raise ValueError('Insufficient stable registered views after selecting targets')
    mapper = pc.IncrementalMapper(cache)
    mapper.begin_reconstruction(rec)
    results = []
    for target in targets:
        image = rec.find_image_with_name(target['name'])
        visible = int(mapper.observation_manager.num_visible_points3D(image.image_id))
        success = bool(mapper.register_next_image(options,image.image_id))
        after = view_state(image)
        results.append(dict(target, success=success, before=before[image.name], after=after,
                            before_support=before[image.name]['support'], after_support=after['support'],
                            visible_points3D=visible))
        print(f'[reregister] {image.name}: native={success}, '
              f'support {before[image.name]["support"]}->{after["support"]}, visible={visible}',flush=True)
    mapper.end_reconstruction(False)
    # EndReconstruction removes unregistered rows from the native model. Restore
    # their database records without inventing a pose, while CSV stays complete.
    rec.load(cache)
    for ident,state in fixed.items():
        image = rec.image(ident)
        if bool(image.has_pose) != state['registered']:
            raise ValueError('A non-target registration state changed')
        if image.has_pose and not np.array_equal(image.cam_from_world().matrix(),np.asarray(state['pose'])):
            raise ValueError('A non-target camera pose changed')
    if set(rec.cameras) != set(cameras) or any(not np.array_equal(rec.camera(i).params,k) for i,k in cameras.items()):
        raise ValueError('Fixed calibration changed')
    assert_surviving_points_unchanged(rec,points)
    for result in results:
        image = rec.find_image_with_name(result['name'])
        if image is None or bool(image.has_pose) != result['success']:
            raise ValueError('Failed target was removed or assigned a fabricated pose')
    return results


def load_inputs(candidate, selection):
    rec, records, report, hashes = load_checkpoint(candidate)
    original, original_rows, selection_report, selection_hashes = load_checkpoint(selection)
    if report['phase'] != 'retriangulation_complete' or selection_report['phase'] != 'joint_complete':
        raise ValueError('Require completed retriangulation and its original joint checkpoint')
    frozen = json.loads((candidate/'prepared.json').read_text(encoding='utf-8'))
    if (frozen['input_completion_sha256'] != digest(selection/'refinement.json') or
            report['manifest_hash'] != selection_report['manifest_hash'] or records != original_rows):
        raise ValueError('Selection checkpoint is not the original pre-triangulation model')
    targets = select_targets(original,records)
    return rec, records, report, {**hashes,**selection_hashes}, frozen, targets


def prepare(candidate, selection, stage, output):
    candidate,selection,stage,output = (Path(p).resolve() for p in (candidate,selection,stage,output))
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (candidate,selection,stage)):
        raise ValueError('Output must be independent of every input')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Refusing to overwrite an existing candidate')
    rec,records,report,hashes,frozen,targets = load_inputs(candidate,selection)
    del rec
    raw_hashes = verify_raw_sources(stage,frozen)
    for name in ('frames.csv','sources.csv'):
        if digest(candidate/name) != raw_hashes[name]:
            raise ValueError('Input does not retain the complete original manifests')
    require_no_sqlite_sidecar(stage/'database.db')
    output.mkdir(parents=True,exist_ok=True)
    temporary = output/'database.copying.db'
    shutil.copyfile(stage/'database.db',temporary)
    if digest(temporary) != raw_hashes['database.db']:
        raise ValueError('Copied raw snapshot hash changed')
    temporary.replace(output/'database.db')
    for name in ('frames.csv','sources.csv'):
        shutil.copy2(candidate/name,output/name)
    save_json(output/'targets.json',targets)
    save_json(output/'prepared.json',dict(manifest_hash=report['manifest_hash'],
              source_file_sha256=frozen['source_file_sha256'],input_file_sha256=hashes,
              database_sha256=raw_hashes['database.db'],targets_sha256=digest(output/'targets.json'),
              sampled=len(records),selection_rule='Original joint support <30 or unregistered',
              pipeline_retriangulation_done=has_retriangulated_structure(report),
              phase='prepared',runtime_published=False))
    print(f'[prepare] {len(targets)} targets; full {len(records)} rows retained: {output}',flush=True)


def run(candidate, selection, stage, output):
    candidate,selection,stage,output = (Path(p).resolve() for p in (candidate,selection,stage,output))
    if any((output/name).exists() for name in ('sparse','reregistration.json','provenance.json')):
        raise ValueError('Candidate already started; refusing an implicit rerun')
    prepared = json.loads((output/'prepared.json').read_text(encoding='utf-8'))
    if any(digest(Path(path)) != sha for path,sha in prepared['input_file_sha256'].items()):
        raise ValueError('Input checkpoint changed since preparation')
    rec,records,source_report,hashes,frozen,targets = load_inputs(candidate,selection)
    verify_raw_sources(stage,prepared)
    if source_report['manifest_hash'] != prepared['manifest_hash']:
        raise ValueError('Prepared manifest mismatch')
    if (digest(output/'targets.json') != prepared['targets_sha256'] or
            json.loads((output/'targets.json').read_text(encoding='utf-8')) != targets):
        raise ValueError('Prepared target selection changed')
    for name in ('frames.csv','sources.csv'):
        if digest(output/name) != digest(candidate/name):
            raise ValueError('Prepared manifest rows changed')
    require_no_sqlite_sidecar(output/'database.db')
    if digest(output/'database.db') != prepared['database_sha256']:
        raise ValueError('Independent database snapshot changed')
    opts = registration_options(rec.cameras)
    write_provenance(output,prepared,opts)
    started = time.monotonic()
    cache_opts = pc.DatabaseCacheOptions()
    cache_opts.min_num_matches = 15
    cache_opts.load_all_images = True
    cache_opts.image_names = {r['name'] for r in records}
    database = pc.Database.open(output/'database.db')
    try:
        cache = pc.DatabaseCache.create(database,cache_opts)
    finally:
        database.close()
    input_points = rec.num_points3D()
    results = reregister_targets(rec,cache,targets)
    if any(digest(Path(path)) != sha for path,sha in hashes.items()):
        raise ValueError('Input checkpoint changed during re-registration')
    verify_raw_sources(stage,prepared)
    write_outputs(rec,records,results,targets,output,prepared['manifest_hash'],
                  input_points,time.monotonic()-started,
                  held_out_sources=source_report.get('held_out_sources',[]),
                  training_partition=source_report.get('training_partition'),
                  pipeline_retriangulation_done=has_retriangulated_structure(source_report))


def write_outputs(rec, records, results, targets, output, manifest_hash, input_points, elapsed_s,
                  *, pipeline_retriangulation_done=True, held_out_sources=None, training_partition=None):
    """Same complete model/status/report writing path used by the real stage."""
    output = Path(output)
    rec.update_point_3d_errors()
    by_name = {im.name:im for im in rec.images.values()}
    target_names = {r['name'] for r in targets}
    statuses = [dict(row,registered=bool(by_name[row['name']].has_pose),
                     support=int(by_name[row['name']].num_points3D),targeted=row['name'] in target_names)
                for row in records]
    save_json(output/'frame_status.json',statuses)
    final = output/'sparse/0'
    final.mkdir(parents=True)
    rec.write(final)
    report = summarize_model(rec,records)
    report.update(manifest_hash=manifest_hash,phase='reregistration_complete',
                  held_out_sources=list(held_out_sources or []),training_partition=training_partition,
                  elapsed_s=elapsed_s,input_points=input_points,
                  removed_short_track_points=input_points-rec.num_points3D(),targets=results,
                  target_count=len(results),native_success_count=sum(r['success'] for r in results),
                  unknown_names=[r['name'] for r in statuses if not r['registered']],
                  model_sha256={p.name:digest(p) for p in final.glob('*.bin')},
                  frames_sha256=digest(output/'frames.csv'),sources_sha256=digest(output/'sources.csv'),
                  frame_status_sha256=digest(output/'frame_status.json'),
                  intrinsics=next(iter(rec.cameras.values())).params.tolist(),
                  registered_views_with_fewer_than_3_points=under_supported_views(rec),
                  bundle_adjustment_done=False,
                  retriangulation_done=bool(pipeline_retriangulation_done),
                  pipeline_retriangulation_done=bool(pipeline_retriangulation_done),
                  retriangulation_in_this_stage=False,
                  non_target_poses_fixed=True,intrinsics_fixed=True,surviving_point_coordinates_fixed=True,
                  navigation_accepted=False,runtime_published=False)
    usable = report['numerically_valid'] and rec.num_points3D()>0
    if not usable:
        report['phase'] = 'reregistration_failed'
    save_json(output/('reregistration.json' if usable else 'reregistration_failed.json'),report)
    print(json.dumps({key:report[key] for key in ('registered','landmarks','target_count',
          'native_success_count','unknown_names','mean_reprojection_px','elapsed_s')},indent=2),flush=True)
    if not usable:
        raise RuntimeError('Re-registration failed numerical validation')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=DEFAULT_INPUT)
    parser.add_argument('--selection',type=Path,default=DEFAULT_SELECTION)
    parser.add_argument('--stage',type=Path,default=STAGE)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only',action='store_true')
    mode.add_argument('--run-only',action='store_true')
    args = parser.parse_args()
    if not args.run_only:
        prepare(args.input,args.selection,args.stage,args.output)
    if not args.prepare_only:
        run(args.input,args.selection,args.stage,args.output)


if __name__ == '__main__':
    main()
