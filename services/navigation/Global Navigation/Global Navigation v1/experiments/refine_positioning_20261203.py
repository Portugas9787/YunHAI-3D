"""Refine one saved global-positioning checkpoint in a standalone PCG process.

Run fixed-rotation first, then joint from its completed output. Each invocation
reads only a model and its manifests, never the matching database. Native
negative-depth, normalized reprojection, and triangulation-angle filters remove
bad observations, not video samples or registered camera identities.
Retriangulation requires the matching graph and is a separate explicit stage;
this model-only command does not claim to have performed it. No solve.json or
runtime-map update is produced. Solver seconds are not a hard wall-clock limit.
"""
import argparse
from collections import Counter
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
from position_all_videos_20261203 import CANDIDATES, DEFAULT_OUTPUT, SOURCE_ORDER, digest, read_rows, save_json, summarize_model


def validate_recording_partition(records, report):
    held_out=report.get('held_out_sources',[])
    if held_out not in ([],['video7.mp4']):
        raise ValueError('Unrecognized recording partition')
    expected=[source for source in SOURCE_ORDER if source not in held_out]
    count=4884 if held_out else 5197
    counts=dict(Counter(r['source'] for r in records))
    if len(records)!=count or len({r['name'] for r in records})!=count or set(counts)!=set(expected):
        raise ValueError(f'Input must retain all {count} sample rows of its declared training partition')
    if counts!={r['file']:r['sampled'] for r in report['training_sources']}:
        raise ValueError('Input sampled counts disagree with completion marker')


def load_checkpoint(candidate):
    candidate = Path(candidate).resolve()
    markers = [candidate/name for name in ('refinement.json','positioning.json','retriangulation.json','reregistration.json')
               if (candidate/name).is_file()]
    if len(markers) != 1:
        raise ValueError('Expected exactly one completed stage completion marker')
    marker = markers[0]
    report = json.loads(marker.read_text(encoding='utf-8'))
    if report.get('phase') not in ('positioning_complete','fixed_rotation_complete','joint_complete','retriangulation_complete','reregistration_complete'):
        raise ValueError('Input stage is not complete')
    if report.get('numerically_valid') is not True:
        raise ValueError('Input stage failed its numerical validity check')
    records = read_rows(candidate/'frames.csv')
    validate_recording_partition(records,report)
    for name,key in (('frames.csv','frames_sha256'),('sources.csv','sources_sha256')):
        if digest(candidate/name)!=report.get(key):
            raise ValueError(f'Input manifest checksum changed: {name}')
    model = candidate/'sparse/0'
    model_hashes = report.get('model_sha256',{})
    if not {'cameras.bin','images.bin','points3D.bin'}.issubset(model_hashes):
        raise ValueError('Model hashes are incomplete')
    watched = {str(marker):digest(marker), str(candidate/'frames.csv'):report['frames_sha256'],
               str(candidate/'sources.csv'):report['sources_sha256']}
    for name,sha in model_hashes.items():
        if Path(name).name!=name or not (model/name).is_file() or digest(model/name)!=sha:
            raise ValueError(f'Input model checksum changed: {name}')
        watched[str(model/name)] = sha
    rec = pc.Reconstruction(model)
    if rec.num_reg_images()<3 or rec.num_points3D()==0 or rec.num_cameras()!=1:
        raise ValueError('Empty or unexpected input model')
    known = {r['name'] for r in records}
    if any(im.has_pose and im.name not in known for im in rec.images.values()):
        raise ValueError('Input has registered images outside the source manifest')
    if rec.num_reg_images()!=report['registered']:
        raise ValueError('Model registration count disagrees with completion marker')
    return rec, records, report, watched


def pcg_options(*, phase, seconds=300., iterations=35, threads=4):
    if phase not in ('fixed-rotation','joint') or not math.isfinite(seconds) or seconds<=0 or iterations<1 or not 1<=threads<=6:
        raise ValueError('Invalid phase, positive solver budget, or thread count (1..6)')
    opts = pc.BundleAdjustmentOptions()
    opts.backend = pc.BundleAdjustmentBackend.CERES
    opts.refine_focal_length = False
    opts.refine_principal_point = False
    opts.refine_extra_params = False
    opts.refine_sensor_from_rig = False
    opts.refine_rig_from_world = True
    opts.refine_points3D = True
    opts.min_track_length = 3
    opts.constant_rig_from_world_rotation = phase=='fixed-rotation'
    opts.ceres.use_gpu = False
    opts.ceres.auto_select_solver_type = False
    opts.ceres.loss_function_type = pc.LossFunctionType.HUBER
    opts.ceres.loss_function_scale = 1.
    solver = opts.ceres.solver_options
    solver.linear_solver_type = type(solver.linear_solver_type).ITERATIVE_SCHUR
    solver.preconditioner_type = type(solver.preconditioner_type).SCHUR_JACOBI
    solver.use_explicit_schur_complement = False
    solver.num_threads = int(threads)
    solver.max_num_iterations = int(iterations)
    solver.max_linear_solver_iterations = 100
    solver.max_solver_time_in_seconds = float(seconds)
    solver.function_tolerance = 1e-5
    solver.minimizer_progress_to_stdout = True
    return opts


def filter_geometry(rec, max_normalized_error, *, include_reprojection=True):
    manager = pc.ObservationManager(rec)
    counts = dict(negative_depth=manager.filter_observations_with_negative_depth())
    if include_reprojection:
        counts['large_normalized_reprojection'] = manager.filter_points3D_with_large_reprojection_error(
            float(max_normalized_error),set(rec.point3D_ids()),pc.ReprojectionErrorType.NORMALIZED)
        counts['small_triangulation_angle'] = manager.filter_points3D_with_small_triangulation_angle(
            1.,set(rec.point3D_ids()))
        counts['short_track'] = manager.filter_points3D_with_short_tracks(3)
    return counts


def under_supported_views(rec):
    # Image exposes this count as a property, unlike Reconstruction's method.
    return [im.name for im in rec.images.values() if im.has_pose and im.num_points3D < 3]


def has_retriangulated_structure(report):
    return bool(report.get('pipeline_retriangulation_done',report.get('retriangulation_done',False))
                or report.get('phase')=='retriangulation_complete')


def run(candidate, output, *, phase='joint', seconds=300., iterations=35, threads=4, max_normalized_error=None):
    candidate, output = Path(candidate).resolve(), Path(output).resolve()
    if output.is_relative_to(candidate) or candidate.is_relative_to(output):
        raise ValueError('Output must be independent of the input checkpoint')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Refusing to overwrite a previous stage')
    opts = pcg_options(phase=phase,seconds=seconds,iterations=iterations,threads=threads)
    threshold = max_normalized_error if max_normalized_error is not None else (.03 if phase=='fixed-rotation' else .01)
    if not math.isfinite(threshold) or threshold<=0:
        raise ValueError('Normalized reprojection threshold must be positive')
    rec, records, source_report, hashes = load_checkpoint(candidate)
    pipeline_retriangulation_done = has_retriangulated_structure(source_report)
    before_ids = {ident:(im.name,bool(im.has_pose)) for ident,im in rec.images.items()}
    before_k = next(iter(rec.cameras.values())).params.copy()
    before_points = rec.num_points3D()
    before_error = rec.compute_mean_reprojection_error()
    output.mkdir(parents=True)
    for name in ('frames.csv','sources.csv'):
        shutil.copy2(candidate/name,output/name)
    save_json(output/'provenance.json',dict(source_candidate=str(candidate),source_file_sha256=hashes,
              manifest_hash=source_report['manifest_hash'],phase=phase,solver='ITERATIVE_SCHUR',
              preconditioner='SCHUR_JACOBI',explicit_schur=False,auto_select_solver_type=False,
              max_iterations=iterations,max_linear_iterations=100,solver_seconds=seconds,
              threads=threads,gpu_enabled=False,shared_calibration_verified=False,
              normalized_reprojection_threshold=threshold,min_triangulation_angle_deg=1.,
              retriangulation_done=pipeline_retriangulation_done,
              pipeline_retriangulation_done=pipeline_retriangulation_done,
              retriangulation_in_this_stage=False,database_loaded=False,runtime_published=False))
    # Remove invalid depth before evaluating the residuals. Keep GP's looser
    # angular/reprojection support until this stage's pose optimization finishes.
    filtered_before = filter_geometry(rec,threshold,include_reprojection=False)
    if rec.num_points3D()==0:
        raise ValueError('No valid-depth structure remains before BA')
    config = pc.BundleAdjustmentConfig()
    for ident in rec.reg_image_ids():
        config.add_image(ident)
    config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    print(f'[pcg] {phase}: {rec.num_reg_images()} views / {rec.num_points3D()} points; no DB cache',flush=True)
    started = time.monotonic()
    adjuster = pc.create_default_bundle_adjuster(opts,config,rec)
    summary = adjuster.solve()
    elapsed = time.monotonic()-started
    solver_report = dict(is_solution_usable=summary.is_solution_usable(),
                         termination_type=str(summary.termination_type),
                         brief_report=summary.brief_report(),summary_text=summary.summary())
    del adjuster
    filtered_after = filter_geometry(rec,threshold)
    rec.update_point_3d_errors()
    if {ident:(im.name,bool(im.has_pose)) for ident,im in rec.images.items()} != before_ids:
        raise ValueError('Filtering/BA unexpectedly changed image membership or registration')
    if not np.allclose(next(iter(rec.cameras.values())).params,before_k,rtol=0,atol=1e-7):
        raise ValueError('Fixed calibration unexpectedly changed')
    if any(digest(Path(path))!=sha for path,sha in hashes.items()):
        raise ValueError('Input checkpoint changed while solving')
    final = output/'sparse/0'
    final.mkdir(parents=True)
    rec.write(final)
    report = summarize_model(rec,records)
    report.update(manifest_hash=source_report['manifest_hash'],
                  held_out_sources=source_report.get('held_out_sources',[]),
                  training_partition=source_report.get('training_partition'),
                  phase=phase.replace('-','_')+'_complete',solver=solver_report,elapsed_s=elapsed,
                  input_points=before_points,input_mean_reprojection_px=before_error,
                  filtered_before=filtered_before,filtered_after=filtered_after,
                  source_candidate=str(candidate),input_file_sha256=hashes,
                  model_sha256={p.name:digest(p) for p in final.glob('*.bin')},
                  frames_sha256=digest(output/'frames.csv'),sources_sha256=digest(output/'sources.csv'),
                  intrinsics=next(iter(rec.cameras.values())).params.tolist(),
                  registered_views_with_fewer_than_3_points=under_supported_views(rec),
                  retriangulation_done=pipeline_retriangulation_done,
                  pipeline_retriangulation_done=pipeline_retriangulation_done,
                  retriangulation_in_this_stage=False,navigation_accepted=False,runtime_published=False)
    usable = solver_report['is_solution_usable'] and report['numerically_valid'] and rec.num_points3D()>0
    marker = 'refinement.json' if usable else 'refinement_failed.json'
    if not usable:
        report['phase'] = phase.replace('-','_')+'_failed'
    save_json(output/marker,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('trajectory','input_file_sha256','solver')},indent=2),flush=True)
    if not usable:
        raise RuntimeError('PCG stage failed usability/numerical checks; diagnostic model retained without completion marker')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--phase',choices=('fixed-rotation','joint'),default='fixed-rotation')
    parser.add_argument('--seconds',type=float,default=300.)
    parser.add_argument('--iterations',type=int,default=35)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--max-normalized-error',type=float)
    args = parser.parse_args()
    output = args.output or CANDIDATES/('global_pcg_'+args.phase.replace('-','_'))
    run(args.input,output,phase=args.phase,seconds=args.seconds,iterations=args.iterations,
        threads=args.threads,max_normalized_error=args.max_normalized_error)


if __name__=='__main__':
    main()
