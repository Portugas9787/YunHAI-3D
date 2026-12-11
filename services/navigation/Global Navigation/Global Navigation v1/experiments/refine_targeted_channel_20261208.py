"""One bounded route-only BA using targeted aisle constraints and stable old anchors."""
import argparse
import math
import shutil
import time
import traceback
import numpy as np
import pycolmap as pc
import build_channel_map_20261208 as build
from build_channel_map_20261208 import WORK, BASE, load, save_json, digest, model_hashes
from refine_positioning_20261203 import pcg_options, filter_geometry
from retriangulate_positioning_20261203 import triangulation_options
from audit_channel_aisle_20261208 import read_runtime_centers

RAW=WORK/'reconstruction_targeted'
TRI=WORK/'candidates/targeted_triangulated'
FINAL=WORK/'candidates/targeted_anchored_recovery'
FREE={f'route_sample{i}.mp4' for i in range(1,7)}


def fixed_pose_diagnostics(rec, before):
    rotations,translations={},{}
    for i,old in before.items():
        pose=rec.image(i).cam_from_world().matrix()
        rotations[i]=float(np.max(np.abs(pose[:,:3]-old[:,:3])))
        translations[i]=float(np.max(np.abs(pose[:,3]-old[:,3])))
    ri=max(rotations,key=rotations.get);ti=max(translations,key=translations.get)
    return dict(rotation_max_abs=rotations[ri],translation_max_abs=translations[ti],
                rotation_image_id=int(ri),translation_image_id=int(ti),
                finite=all(math.isfinite(v) for v in [*rotations.values(),*translations.values()]))


def prepare():
    original=WORK/'reconstruction'
    proof=load(WORK/'targeted_aisle_probe/completed.json')
    if digest(WORK/'targeted_aisle_probe/database.db') != proof['database_sha256']:
        raise ValueError('Completed targeted matching DB changed')
    if digest(original/'database.db') != proof['base_database_sha256']:
        raise ValueError('Targeted matching baseline changed')
    if RAW.exists():raise FileExistsError('Preserve existing augmented raw stage')
    RAW.mkdir();(RAW/'images').mkdir()
    for name in ('inputs.json','frames.csv','sources.csv','query_camera.json','preparation.complete','input_integrity.json'):
        shutil.copy2(original/name,RAW/name)
    shutil.copy2(WORK/'targeted_aisle_probe/database.db',RAW/'database.db')
    for p in (original/'images').iterdir():
        try:(RAW/'images'/p.name).hardlink_to(p)
        except OSError:shutil.copy2(p,RAW/'images'/p.name)
    info=load(RAW/'inputs.json')
    save_json(RAW/'matching.complete',dict(manifest_hash=info['manifest_hash'],database_sha256=proof['database_sha256'],
        held_out_sources=info['held_out_sources'],parent_matching_sha256=digest(original/'matching.complete'),
        targeted_completion_sha256=digest(WORK/'targeted_aisle_probe/completed.json'),
        targeted_request_sha256=proof['request_sha256'],additional_strong_pairs=proof['new_strong_pairs']))
    build.RAW=RAW;build.seal_inputs()


def triangulate():
    build.RAW=RAW;info,rows=build.checked_inputs()
    if TRI.exists():raise FileExistsError('Preserve prior triangulation candidate')
    TRI.mkdir(parents=True)
    source=WORK/'candidates/registered_v2'
    previous=load(source/'completed.json')
    if model_hashes(source/'sparse/0')!=previous['model_sha256']:raise ValueError('Registered checkpoint changed')
    rec=pc.Reconstruction(source/'sparse/0')
    poses={i:rec.image(i).cam_from_world().matrix().copy() for i in rec.reg_image_ids()}
    cache,evidence=build.cache_from_disposable_copy(RAW/'database.db',TRI/'database.db',{r['name'] for r in rows})
    rec.load(cache)
    manager=pc.ObservationManager(rec,cache.correspondence_graph)
    tri=pc.IncrementalTriangulator(cache.correspondence_graph,rec,manager)
    opts=triangulation_options()
    selected={r['name'] for r in load(WORK/'targeted_aisle_probe/request.json')['queries']+load(WORK/'targeted_aisle_probe/request.json')['references']}
    counts=dict(triangulated=0)
    for im in rec.images.values():
        if im.has_pose and im.name in selected:counts['triangulated']+=tri.triangulate_image(opts,im.image_id)
    counts['completed']=tri.complete_all_tracks(opts);counts['merged']=tri.merge_all_tracks(opts)
    filtered=filter_geometry(rec,.01);rec.update_point_3d_errors()
    if any(not np.array_equal(rec.image(i).cam_from_world().matrix(),pose) for i,pose in poses.items()):
        raise ValueError('Native triangulation unexpectedly moved a camera')
    build.write_model(rec,TRI,info,rows,phase='targeted_tracks_augmented',triangulation=counts,filtered=filtered,
        parent_completion_sha256=digest(source/'completed.json'),parent_model_sha256=previous['model_sha256'],
        native_database_copy=evidence,training_database_sha256=digest(RAW/'database.db'),matching_complete_sha256=digest(RAW/'matching.complete'))


def refine():
    build.RAW=RAW;info,rows=build.checked_inputs();previous=load(TRI/'completed.json')
    if FINAL.exists():raise FileExistsError('Preserve prior anchored BA')
    if model_hashes(TRI/'sparse/0')!=previous['model_sha256']:raise ValueError('Targeted triangulation changed')
    rec=pc.Reconstruction(TRI/'sparse/0');by_name={r['name']:r['source'] for r in rows}
    cfg=pc.BundleAdjustmentConfig();fixed={}
    for i in rec.reg_image_ids():
        im=rec.image(i);cfg.add_image(i)
        if by_name[im.name] not in FREE:
            cfg.set_constant_rig_from_world_pose(im.frame_id)
            fixed[i]=im.cam_from_world().matrix().copy()
    before_k={i:c.params.copy() for i,c in rec.cameras.items()}
    before_ids=set(rec.reg_image_ids())
    before_error=rec.compute_mean_reprojection_error()
    opts=pcg_options(phase='joint',seconds=120.,iterations=35,threads=4)
    print(f'[targeted] BA: {len(fixed)} fixed old cameras, {rec.num_reg_images()-len(fixed)} free route cameras',flush=True)
    FINAL.mkdir(parents=True)
    start=time.monotonic();adjuster=pc.create_default_bundle_adjuster(opts,cfg,rec)
    constructor=fixed_pose_diagnostics(rec,fixed)
    save_json(FINAL/'constructor_invariants.json',constructor)
    print(f'[targeted] constructor fixed-pose diagnostics: {constructor}',flush=True)
    if not constructor['finite'] or constructor['rotation_max_abs']>1e-14 or constructor['translation_max_abs']!=0:
        failed=FINAL/'native_constructor_failed';failed.mkdir();rec.write(failed)
        save_json(FINAL/'rejected.json',dict(phase='constructor_anchor_invariant_failed',diagnostics=constructor))
        raise ValueError('Native constructor changed anchors beyond quaternion roundoff')
    normalized={i:rec.image(i).cam_from_world().matrix().copy() for i in fixed}
    try:
        summary=adjuster.solve()
        solver=dict(usable=summary.is_solution_usable(),termination=str(summary.termination_type),report=summary.summary())
    except Exception as exc:
        failed=FINAL/'native_exception/sparse/0';failed.mkdir(parents=True);rec.write(failed)
        save_json(FINAL/'rejected.json',dict(phase='native_solver_exception',exception=repr(exc),
            traceback=traceback.format_exc(),constructor_invariants=constructor,solver_seconds=120.,
            model_sha256=model_hashes(failed),model_unvalidated=True))
        raise
    del adjuster
    solved=fixed_pose_diagnostics(rec,normalized)
    k_unchanged=set(rec.cameras)==set(before_k) and all(np.array_equal(rec.camera(i).params,k) for i,k in before_k.items())
    membership_unchanged=set(rec.reg_image_ids())==before_ids
    # Persist native output BEFORE any invariant/geometry rejection, including raw solver diagnostics.
    native=FINAL/'native_result/sparse/0';native.mkdir(parents=True);rec.write(native)
    save_json(FINAL/'native_result/result.json',dict(solver=solver,constructor_invariants=constructor,
        solver_fixed_pose_invariants=solved,fixed_intrinsics_unchanged=k_unchanged,
        registered_membership_unchanged=membership_unchanged,model_sha256=model_hashes(native),solver_seconds=120.))
    filtered=filter_geometry(rec,.01);rec.update_point_3d_errors()
    delta=max(float(np.max(np.abs(rec.image(i).cam_from_world().matrix()-pose))) for i,pose in fixed.items())
    invariants_ok=(solved['finite'] and solved['rotation_max_abs']==0 and solved['translation_max_abs']==0
                   and math.isfinite(delta) and delta<=1e-14 and k_unchanged and membership_unchanged)
    old=read_runtime_centers(BASE/'sparse/0/images.bin')
    moves=[float(np.linalg.norm(im.projection_center()-old[im.name])) for im in rec.images.values() if im.has_pose and im.name in old]
    report=build.write_model(rec,FINAL,info,rows,phase='anchored_route_bundle_adjusted',solver=solver,
        elapsed_s=time.monotonic()-start,input_reprojection_px=before_error,filtered=filtered,
        fixed_sources=[s for s in info['sources'] if s not in FREE],free_sources=[s for s in info['sources'] if s in FREE],
        fixed_registered_cameras=len(fixed),free_registered_cameras=rec.num_reg_images()-len(fixed),
        maximum_fixed_old_camera_matrix_change=delta,all_poses_free_except_gauge=False,focal_length_fixed=True,
        fixed_pose_invariants=dict(constructor=constructor,solver=solved,
            fixed_intrinsics_unchanged=k_unchanged,registered_membership_unchanged=membership_unchanged),
        old_camera_displacement_p50_p95_max=np.percentile(moves,[50,95,100]).tolist(),
        parent_completion_sha256=digest(TRI/'completed.json'),parent_model_sha256=previous['model_sha256'],
        training_database_sha256=previous['training_database_sha256'],matching_complete_sha256=previous['matching_complete_sha256'],
        geometry_policy='Old eleven source-camera poses remain fixed anchors (constructor quaternion normalization <=1e-14 only, solver pose changes exactly zero); route_sample1..6 cameras and triangulated points are optimized from verified multiview constraints, without XY snapping')
    if not invariants_ok or not solver['usable'] or not report['numerically_valid'] or not report['trajectory']['usable_continuity']:
        (FINAL/'completed.json').rename(FINAL/'rejected.json')
        raise ValueError('Anchored route BA did not pass solver/numerical/continuity checks')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('prepare','triangulate','refine'))
    args=parser.parse_args();pc.logging.minloglevel=int(pc.logging.WARNING);globals()[args.stage]()
