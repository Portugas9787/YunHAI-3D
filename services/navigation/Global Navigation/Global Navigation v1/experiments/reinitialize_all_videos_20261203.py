"""Reinitialize all 17 recordings with GLOMAP, using no existing camera poses.

The complete matched database is snapshotted into an independent candidate.
The shared old K is fixed by default; --refine-focal enables one shared focal
length. Per-BA time budgets do not impose a hard timeout on the whole pipeline.
COLMAP 4.2.1 global_mapping does not call its separate view-graph calibrator.
This experiment intentionally never calls calibrate_view_graph; the native
relative-pose decomposition uses the supplied K without changing it.
No source database, input model, sample manifest, or runtime map is modified.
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
STAGE = ROOT/'.cache/all_videos_20261203/reconstruction'
CANDIDATES = ROOT/'.cache/all_videos_20261203/candidates'
sys.path.insert(0,str(ROOT/'experiments'))
sys.path.insert(0,str(ROOT/'app'))
from build_all_videos_20261203 import SOURCE_ORDER, digest, read_rows, readonly, writable, save_json
from builder.trajectory_quality import trajectory_diagnostics


def validate_input(stage):
    stage = Path(stage).resolve()
    if not (stage/'matching.complete').is_file():
        raise ValueError('Input matching is not complete; refusing a partly written database')
    manifest = json.loads((stage/'inputs.json').read_text(encoding='utf-8'))
    matching = json.loads((stage/'matching.complete').read_text(encoding='utf-8'))
    if not manifest.get('manifest_hash') or manifest['manifest_hash'] != matching.get('manifest_hash'):
        raise ValueError('Completed matching and source manifest disagree')
    records = read_rows(stage/'frames.csv')
    if not records:
        raise ValueError('Empty source manifest')
    names = {r['name'] for r in records}
    if len(names) != len(records) or {r['source'] for r in records} != set(SOURCE_ORDER):
        raise ValueError('Expected unique samples from all 17 recordings')
    for source in SOURCE_ORDER:
        rows = sorted((r for r in records if r['source']==source),key=lambda r:float(r['time']))
        times = [float(r['time']) for r in rows]
        if not np.isfinite(times).all() or any(b<=a for a,b in zip(times,times[1:])):
            raise ValueError(f'Invalid source times: {source}')
    missing_images = [name for name in names if not (stage/'images'/name).is_file()]
    if missing_images:
        raise ValueError(f'Missing {len(missing_images)} source JPEGs')
    with readonly(stage/'database.db') as db:
        database_names = {name for (name,) in db.execute('SELECT name FROM images')}
        if database_names != names:
            raise ValueError('Database image names do not equal the full source manifest')
        counts = {table: db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
                  for table in ('images','keypoints','descriptors','matches','two_view_geometries')}
        if counts['keypoints'] != len(records) or counts['descriptors'] != len(records):
            raise ValueError('Input features are incomplete')
        usable = db.execute('SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15').fetchone()[0]
        if usable < 3:
            raise ValueError('Too few usable verified image pairs for reinitialization')
        cameras = list(db.execute('SELECT camera_id,model,width,height,params,prior_focal_length FROM cameras'))
        if len(cameras)!=1 or cameras[0][1:4]!=(0,960,540):
            raise ValueError('This comparison expects the original shared 960x540 SIMPLE_PINHOLE camera')
        if list(db.execute('PRAGMA foreign_key_check')):
            raise ValueError('Input database has broken references')
    camera = cameras[0]
    stats = dict(counts,usable_verified_pairs=usable,
                 source_counts=dict(Counter(r['source'] for r in records)),
                 camera_id=camera[0],intrinsics=np.frombuffer(camera[4],np.float64).tolist(),
                 prior_focal_length=bool(camera[5]))
    return records, manifest, matching, stats


def options_for(names, *, refine_focal=False, track_cap=200000, ba_seconds=300., ba_iterations=35):
    # Audited against the installed version's GlobalMapping ->
    # RunGlobalMapperImpl -> GlobalPipeline -> GlobalMapper call chain. There
    # is no skip_view_graph_calibration option in 4.2.1: calibration is a
    # separate function and is not part of this call chain. Fail before any
    # expensive work if a future version could change that contract.
    if pc.__version__ != '4.2.1':
        raise ValueError('Re-audit native fixed-K/calibration behavior for this pycolmap version')
    if track_cap<1 or ba_iterations<1 or not math.isfinite(ba_seconds) or ba_seconds<=0:
        raise ValueError('Track cap, BA iterations, and per-BA seconds must be positive')
    opts = pc.GlobalPipelineOptions()
    opts.image_names = list(names)
    opts.num_threads = opts.mapper.num_threads = 6
    opts.random_seed = opts.mapper.random_seed = opts.mapper.global_positioning.random_seed = 71
    opts.min_num_matches = 15
    opts.multiple_models = True
    opts.mapper.global_positioning.use_gpu = False
    opts.mapper.bundle_adjustment.backend = pc.BundleAdjustmentBackend.CERES
    opts.mapper.bundle_adjustment.ceres.use_gpu = False
    opts.mapper.bundle_adjustment.ceres.solver_options.num_threads = 6
    opts.mapper.bundle_adjustment.ceres.solver_options.max_num_iterations = int(ba_iterations)
    opts.mapper.bundle_adjustment.ceres.solver_options.max_solver_time_in_seconds = float(ba_seconds)
    opts.mapper.bundle_adjustment.refine_focal_length = bool(refine_focal)
    opts.mapper.bundle_adjustment.refine_principal_point = False
    opts.mapper.bundle_adjustment.refine_extra_params = False
    opts.mapper.bundle_adjustment.refine_sensor_from_rig = False
    opts.mapper.bundle_adjustment.refine_rig_from_world = True
    opts.mapper.bundle_adjustment.refine_points3D = True
    opts.mapper.refine_sensor_from_rig = False
    opts.mapper.rotation_averaging.refine_sensor_from_rig = False
    opts.mapper.global_positioning.refine_sensor_from_rig = False
    opts.mapper.keep_max_num_tracks = int(track_cap)
    opts.mapper.track_required_tracks_per_view = 180
    opts.mapper.ba_num_iterations = 2
    opts.mapper.skip_rotation_averaging = False
    opts.mapper.skip_track_establishment = False
    opts.mapper.skip_global_positioning = False
    opts.mapper.skip_bundle_adjustment = False
    opts.mapper.skip_retriangulation = False
    opts.mapper.ba_skip_fixed_rotation_stage = False
    opts.mapper.ba_skip_joint_optimization_stage = False
    return opts


def run(stage,output,*,refine_focal=False,track_cap=200000,ba_seconds=300.,ba_iterations=35):
    stage, output = Path(stage).resolve(),Path(output).resolve()
    if output.is_relative_to(stage) or stage.is_relative_to(output):
        raise ValueError('Candidate output must be independent of the source stage')
    records,manifest,matching,stats = validate_input(stage)
    opts = options_for([r['name'] for r in records],refine_focal=refine_focal,
                       track_cap=track_cap,ba_seconds=ba_seconds,ba_iterations=ba_iterations)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f'Refusing to overwrite an existing candidate: {output}')
    output.mkdir(parents=True,exist_ok=True)
    watched = [stage/name for name in ('inputs.json','frames.csv','sources.csv','matching.complete','database.db')]
    hashes = {str(path):digest(path) for path in watched}
    temporary = output/'database.snapshot.db'
    with readonly(stage/'database.db') as source, writable(temporary) as destination:
        source.backup(destination)
    database = output/'database.db'
    temporary.replace(database)
    snapshot_hash = digest(database)
    with readonly(database) as db:
        if db.execute('SELECT COUNT(*) FROM images').fetchone()[0]!=len(records) or db.execute(
                'SELECT COUNT(*) FROM two_view_geometries').fetchone()[0]!=stats['two_view_geometries']:
            raise ValueError('Database snapshot does not match the verified source counts')
    for name in ('frames.csv','sources.csv'):
        shutil.copy2(stage/name,output/name)
    provenance = dict(manifest_hash=manifest['manifest_hash'],source_stage=str(stage),
                      source_file_sha256=hashes,snapshot_database_sha256_before_solve=snapshot_hash,
                      source_database_stats=stats,matching_completion=matching,
                      initialized_from_existing_model=False,old_camera_pose_input=None,
                      all_image_names_supplied=len(records),source_count=len(SOURCE_ORDER),
                      refine_focal_length=bool(refine_focal),shared_calibration_verified=False,
                      pycolmap_version=pc.__version__,
                      view_graph_calibration_called=False,
                      calibration_policy='4.2.1 native global_mapping does not call its separate view-graph calibrator',
                      relative_pose_decomposition_changes_intrinsics=False,
                      initial_global_track_cap=track_cap,required_tracks_per_view=180,
                      ba_rounds=2,per_ba_max_iterations=ba_iterations,per_ba_solver_budget_s=ba_seconds,
                      native_point_only_refinement_max_iterations=50,
                      native_geometric_filtering_enabled=True,retriangulation_enabled=True,
                      cpu_threads=6,gpu_enabled=False,
                      timing_limit='Per-BA solver budgets only; no whole-pipeline hard timeout',
                      runtime_published=False)
    save_json(output/'provenance.json',provenance)
    native_output = output/'global'
    native_output.mkdir()
    print(f'[global-reset] Reinitializing {len(records)} images / 17 sources; '
          f'{stats["two_view_geometries"]} evaluated pairs; no old pose input',flush=True)
    started = time.monotonic()
    models = pc.global_mapping(database,stage/'images',native_output,options=opts)
    elapsed = time.monotonic()-started
    if not models:
        raise RuntimeError('Global mapper returned no model; independent diagnostic artifacts retained')
    model_stats = {str(key):dict(registered=value.num_reg_images(),landmarks=value.num_points3D())
                   for key,value in models.items()}
    rec = max(models.values(),key=lambda model:model.num_reg_images())
    if rec.num_reg_images()<3 or rec.num_points3D()==0:
        raise RuntimeError('Global mapper returned only empty or undersupported models')
    if not refine_focal and not np.allclose(next(iter(rec.cameras.values())).params,stats['intrinsics'],rtol=0,atol=1e-7):
        raise ValueError('Fixed-K comparison changed the shared camera intrinsics')
    if any(digest(Path(path))!=sha for path,sha in hashes.items()):
        raise ValueError('A source artifact changed during global solve; completion withheld')
    rec.update_point_3d_errors()
    final = output/'sparse/0'
    final.mkdir(parents=True)
    rec.write(final)
    # Its gauge is new: copying the old vertical.json would silently misorient it.
    training,per_source = [],{}
    for source in SOURCE_ORDER:
        rows = [r for r in records if r['source']==source]
        tuples = [(r['name'],int(r['frame']),float(r['time']),source,int(r['source_id'])) for r in rows]
        count = sum((im:=rec.find_image_with_name(r['name'])) is not None and im.has_pose for r in rows)
        training.append(dict(file=source,sampled=len(rows),registered=count))
        try:
            per_source[source] = trajectory_diagnostics(rec,tuples)
        except ValueError as error:
            per_source[source] = dict(registered=count,usable_continuity=False,reason=str(error))
    quality = dict(per_source=per_source,usable_continuity=all(q['usable_continuity'] for q in per_source.values()),
                   severe_jump_count=sum(q.get('severe_jump_count',0) for q in per_source.values()),
                   limitation='Continuity screening only; no truth, absolute scale, held-out or traversability validation')
    save_json(output/'trajectory_quality.json',quality)
    report = dict(manifest_hash=manifest['manifest_hash'],training_sources=training,excluded_sources=[],held_out_sources=[],
                  registered=rec.num_reg_images(),landmarks=rec.num_points3D(),
                  mean_reprojection_px=rec.compute_mean_reprojection_error(),
                  intrinsics=next(iter(rec.cameras.values())).params.tolist(),
                  refine_focal_length=bool(refine_focal),model_count=len(models),all_model_counts=model_stats,
                  all_sources_present=all(row['registered']>=3 for row in training),
                  initialized_from_existing_model=False,solve_elapsed_s=elapsed,
                  trajectory=quality,source_file_sha256=hashes,
                  provenance_file=str(output/'provenance.json'),candidate_directory=str(final),
                  coordinate_frame='New monocular gauge; not aligned to runtime coordinates or ground plane',
                  runtime_published=False,
                  interpretation='Diagnostic full-graph reinitialization; no smoothing or sample-row removal')
    save_json(output/'solve.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=STAGE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--refine-focal',action='store_true')
    parser.add_argument('--track-cap',type=int,default=200000)
    parser.add_argument('--ba-seconds',type=float,default=300.)
    parser.add_argument('--ba-iterations',type=int,default=35)
    args = parser.parse_args()
    output = args.output or CANDIDATES/('global_reinitialized_refined_focal' if args.refine_focal else 'global_reinitialized_fixed_k')
    run(args.input,output,refine_focal=args.refine_focal,track_cap=args.track_cap,
        ba_seconds=args.ba_seconds,ba_iterations=args.ba_iterations)


if __name__=='__main__':
    main()
