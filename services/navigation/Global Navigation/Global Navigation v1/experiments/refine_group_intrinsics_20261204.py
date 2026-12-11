"""Independent per-recording focal diagnostics and joint BA; never publish.

First run --phase focal-only on a completed shared-camera checkpoint. Camera
poses and 3D coordinates remain fixed while one focal length per recording is
estimated. Then --phase joint may read that independent result for a controlled
joint comparison. Principal points remain fixed and no observations, points,
or input manifest rows are removed. Neither phase proves camera calibration or
navigation accuracy. Solver seconds do not bound total process wall time/RAM.
For video7 holdout evaluation, supply a completed model built from the other
16 recordings from scratch. This script never converts a 17-source model to a
16-source one, nor imports fitted focal lengths from a separate control model.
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from position_all_videos_20261203 import SOURCE_ORDER,digest,read_rows,save_json,summarize_model
from refine_positioning_20261203 import has_retriangulated_structure
from reregister_positioning_20261203 import point_state

# Native ParameterizeRigsAndFrames normalizes quaternions even for fixed poses.
# Allow only float64 rounding during adjuster construction, never solver drift.
ROTATION_NORMALIZATION_ATOL=64*np.finfo(np.float64).eps


def image_state(rec):
    return {i:dict(name=im.name,frame_id=im.frame_id,registered=bool(im.has_pose),
                   points2D=int(im.num_points2D()),points3D=int(im.num_points3D),
                   pose=im.cam_from_world().matrix().copy() if im.has_pose else None)
            for i,im in rec.images.items()}


def check_image_state(rec, before, *, fixed_poses, rotation_atol=0.):
    if set(rec.images)!=set(before):
        raise ValueError('Image membership changed')
    rotation_max=translation_max=0.
    for ident,old in before.items():
        im=rec.image(ident)
        if (im.name,im.frame_id,bool(im.has_pose),im.num_points2D(),im.num_points3D)!=(
                old['name'],old['frame_id'],old['registered'],old['points2D'],old['points3D']):
            raise ValueError('Image identity, registration, or observation count changed')
        if im.has_pose:
            pose=im.cam_from_world().matrix()
            rotation_delta=float(np.max(np.abs(pose[:,:3]-old['pose'][:,:3])))
            translation_delta=float(np.max(np.abs(pose[:,3]-old['pose'][:,3])))
            rotation_max=max(rotation_max,rotation_delta)
            translation_max=max(translation_max,translation_delta)
            if fixed_poses and (not np.isfinite(pose).all() or
                    not math.isfinite(rotation_delta) or rotation_delta>rotation_atol or
                    not np.array_equal(pose[:,3],old['pose'][:,3])):
                raise ValueError(f'Fixed camera pose changed: image_id={ident}, '
                    f'rotation_matrix_max_abs={rotation_delta:.17g}, '
                    f'translation_max_abs={translation_delta:.17g}, '
                    f'rotation_atol={rotation_atol:.17g}')
    return dict(rotation_matrix_max_abs_change=rotation_max,
                translation_max_abs_change=translation_max)


def split_cameras_by_source(rec, records):
    if rec.num_cameras()!=1:
        raise ValueError('Initial grouping requires exactly one shared camera')
    rows={r['name']:r for r in records}
    if len(rows)!=len(records) or any(im.name not in rows for im in rec.images.values()):
        raise ValueError('Duplicate manifest row or model image outside manifest')
    camera=next(iter(rec.cameras.values()))
    if camera.model_name!='SIMPLE_PINHOLE':
        raise ValueError('This comparison only supports SIMPLE_PINHOLE')
    before=image_state(rec)
    ids,xyz=point_state(rec)
    sources=list(dict.fromkeys(r['source'] for r in records))
    original_id=camera.camera_id
    groups={source:(original_id if index==0 else max(original_id,1)+index)
            for index,source in enumerate(sources)}
    width,height,params=camera.width,camera.height,camera.params.copy()
    for source,ident in groups.items():
        if ident!=original_id:
            rec.add_camera(pc.Camera(camera_id=ident,model='SIMPLE_PINHOLE',width=width,
                height=height,params=params.copy(),has_prior_focal_length=camera.has_prior_focal_length))
    rigs=[]
    for ident in groups.values():
        rig=pc.Rig(rig_id=ident)
        rig.add_ref_sensor(rec.camera(ident).sensor_id)
        rigs.append(rig)
    frames=[]
    for image in rec.images.values():
        old_frame=rec.frame(image.frame_id)
        if len(old_frame.image_ids)!=1 or old_frame.rig.num_sensors()!=1:
            raise ValueError('Only trivial one-camera frames can be regrouped')
        pose=image.cam_from_world() if image.has_pose else None
        ident=groups[rows[image.name]['source']]
        new_camera=rec.camera(ident)
        frame=pc.Frame(frame_id=image.frame_id,rig_id=ident)
        frame.add_data_id(pc.data_t(new_camera.sensor_id,image.image_id))
        if pose is not None:
            frame.rig_from_world=pc.Rigid3d(pose.rotation,pose.translation)
        frames.append(frame)
        image.reset_camera_ptr()
        image.camera_id=ident
        image.camera=new_camera
    rec.set_rigs_and_frames(rigs,frames)
    if not rec.is_valid():
        raise ValueError('Grouped camera/rig/frame model is inconsistent')
    check_image_state(rec,before,fixed_poses=True)
    after_ids,after_xyz=point_state(rec)
    if not np.array_equal(ids,after_ids) or not np.array_equal(xyz,after_xyz):
        raise ValueError('Grouping changed existing 3D geometry')
    return groups


def group_options(*, phase, seconds=300., iterations=35, threads=4):
    if phase not in ('focal-only','joint') or not math.isfinite(seconds) or seconds<=0 or iterations<1 or not 1<=threads<=6:
        raise ValueError('Invalid phase, positive solver budget, or CPU thread count')
    opts=pc.BundleAdjustmentOptions()
    opts.backend=pc.BundleAdjustmentBackend.CERES
    opts.refine_focal_length=True
    opts.refine_principal_point=False
    opts.refine_extra_params=False
    opts.refine_rig_from_world=phase=='joint'
    opts.refine_sensor_from_rig=False
    opts.refine_points3D=phase=='joint'
    opts.min_track_length=0
    opts.ceres.use_gpu=False
    opts.ceres.auto_select_solver_type=False
    opts.ceres.loss_function_type=pc.LossFunctionType.HUBER
    opts.ceres.loss_function_scale=1.
    solver=opts.ceres.solver_options
    if phase=='focal-only':
        # Only one free scalar per camera. Avoid a dense M-by-N Jacobian.
        solver.linear_solver_type=type(solver.linear_solver_type).SPARSE_NORMAL_CHOLESKY
    else:
        solver.linear_solver_type=type(solver.linear_solver_type).ITERATIVE_SCHUR
        solver.preconditioner_type=type(solver.preconditioner_type).SCHUR_JACOBI
    solver.use_explicit_schur_complement=False
    solver.num_threads=threads
    solver.max_num_iterations=iterations
    solver.max_linear_solver_iterations=100
    solver.max_solver_time_in_seconds=seconds
    solver.function_tolerance=1e-6
    solver.minimizer_progress_to_stdout=True
    return opts


def solve_grouped_model(rec, records, *, phase, seconds=300., iterations=35, threads=4):
    opts=group_options(phase=phase,seconds=seconds,iterations=iterations,threads=threads)
    known={r['name'] for r in records}
    if any(im.name not in known for im in rec.images.values()):
        raise ValueError('Model contains an image outside the manifest')
    before=image_state(rec)
    before_ids,before_xyz=point_state(rec)
    principal={ident:camera.params[1:].copy() for ident,camera in rec.cameras.items()}
    initial_focal={ident:float(camera.params[0]) for ident,camera in rec.cameras.items()}
    rec.update_point_3d_errors()
    before_error=float(rec.compute_mean_reprojection_error())
    config=pc.BundleAdjustmentConfig()
    for ident in rec.reg_image_ids():config.add_image(ident)
    if phase=='joint':config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    started=time.monotonic()
    adjuster=pc.create_default_bundle_adjuster(opts,config,rec)
    constructor_pose=None
    if phase=='focal-only':
        constructor_pose=check_image_state(rec,before,fixed_poses=True,
            rotation_atol=ROTATION_NORMALIZATION_ATOL)
        constructed=image_state(rec)
    summary=adjuster.solve()
    elapsed=time.monotonic()-started
    result=dict(is_solution_usable=bool(summary.is_solution_usable()),
                termination_type=str(summary.termination_type),brief_report=summary.brief_report(),
                summary_text=summary.summary(),elapsed_s=elapsed,native_options_text=opts.summary(),
                initial_mean_reprojection_px=before_error,
                initial_focal_px={str(k):v for k,v in initial_focal.items()})
    del adjuster
    # All image/observation identities remain exact. After normalization, even
    # rotation matrices must remain bit-for-bit fixed throughout focal solving.
    solver_pose=check_image_state(rec,constructed if phase=='focal-only' else before,
        fixed_poses=phase=='focal-only')
    after_ids,after_xyz=point_state(rec)
    if not np.array_equal(before_ids,after_ids):
        raise ValueError('BA added or removed 3D landmarks')
    if phase=='focal-only':
        point_delta=float(np.max(np.abs(before_xyz-after_xyz))) if before_xyz.size else 0.
        if not np.array_equal(before_xyz,after_xyz):
            raise ValueError(f'Focal-only solve changed fixed 3D coordinates: max_abs={point_delta:.17g}')
        result['fixed_state_diagnostics']=dict(
            constructor_rotation_matrix_atol=ROTATION_NORMALIZATION_ATOL,
            constructor_pose=constructor_pose,solver_pose=solver_pose,
            point_xyz_max_abs_change=point_delta,
            translation_and_points_exact=True,solver_pose_exact=True)
    if set(rec.cameras)!=set(principal) or any(not np.array_equal(camera.params[1:],principal[ident])
                                               for ident,camera in rec.cameras.items()):
        raise ValueError('Fixed principal point or camera membership changed')
    rec.update_point_3d_errors()
    result['final_mean_reprojection_px']=float(rec.compute_mean_reprojection_error())
    result['numerically_valid']=bool(np.isfinite(after_xyz).all() and
        all(np.isfinite(im.cam_from_world().matrix()).all() for im in rec.images.values() if im.has_pose) and
        all(np.isfinite(cam.params).all() and cam.params[0]>0 for cam in rec.cameras.values()) and
        math.isfinite(result['final_mean_reprojection_px']) and 0<=result['final_mean_reprojection_px']<1e6)
    return result


def load_candidate(candidate):
    candidate=Path(candidate).resolve()
    names=('refinement.json','positioning.json','retriangulation.json','reregistration.json','group_intrinsics.json')
    markers=[candidate/name for name in names if (candidate/name).is_file()]
    if len(markers)!=1:raise ValueError('Expected one completed stage marker')
    marker=markers[0]
    report=json.loads(marker.read_text(encoding='utf-8'))
    allowed=('positioning_complete','fixed_rotation_complete','joint_complete','retriangulation_complete',
             'reregistration_complete','group_focal_only_complete','group_joint_complete')
    if report.get('phase') not in allowed or report.get('numerically_valid') is not True:
        raise ValueError('Input stage is incomplete or numerically invalid')
    records=read_rows(candidate/'frames.csv')
    counts=validate_source_manifest(records,report)
    hashes={str(marker):digest(marker)}
    for name,key in (('frames.csv','frames_sha256'),('sources.csv','sources_sha256')):
        if digest(candidate/name)!=report.get(key):raise ValueError('Input manifest checksum changed')
        hashes[str(candidate/name)]=report[key]
    model=candidate/'sparse/0'
    model_hashes=report.get('model_sha256',{})
    if not {'cameras.bin','images.bin','points3D.bin'}.issubset(model_hashes):
        raise ValueError('Incomplete model hash inventory')
    for name,sha in model_hashes.items():
        if Path(name).name!=name or digest(model/name)!=sha:raise ValueError('Input model checksum changed')
        hashes[str(model/name)]=sha
    rec=pc.Reconstruction(model)
    if rec.num_reg_images()!=report['registered'] or rec.num_reg_images()<3 or rec.num_points3D()==0:
        raise ValueError('Empty model or registration count mismatch')
    if rec.num_cameras() not in (1,len(counts)) or any(cam.model_name!='SIMPLE_PINHOLE' for cam in rec.cameras.values()):
        raise ValueError('Expected shared or per-recording SIMPLE_PINHOLE calibration')
    known={r['name'] for r in records}
    if any(im.name not in known for im in rec.images.values()):raise ValueError('Model image outside manifest')
    return rec,records,report,hashes


def validate_source_manifest(records, report):
    counts=dict(Counter(r['source'] for r in records))
    all_sources=set(SOURCE_ORDER)
    if not records or len({r['name'] for r in records})!=len(records) or set(counts) not in (
            all_sources,all_sources-{'video7.mp4'}):
        raise ValueError('Require a complete 16-source held-out or 17-source control manifest')
    expected_holdout=['video7.mp4'] if 'video7.mp4' not in counts else []
    if report.get('held_out_sources',[])!=expected_holdout:
        raise ValueError('Completion marker does not declare the actual held-out query source')
    declared=report['training_sources']
    if len({r['file'] for r in declared})!=len(declared) or counts!={r['file']:r['sampled'] for r in declared}:
        raise ValueError('Source counts disagree with completed report')
    if 'declared_source_counts' in report and counts!=report['declared_source_counts']:
        raise ValueError('Source counts disagree with declared dataset counts')
    return counts


def dataset_metadata(records):
    counts=dict(Counter(r['source'] for r in records))
    excluded=['video7.mp4'] if 'video7.mp4' not in counts else []
    return dict(declared_source_counts=counts,sampled_rows=sum(counts.values()),
                held_out_sources=excluded,excluded_query_sources=excluded,
                dataset_role='training_video7_held_out' if excluded else 'internal_all17_diagnostic',
                query_source_filtered_from_model=False,external_focal_estimate_imported=False)


def summarize_training_model(rec, records):
    report=summarize_model(rec,records)
    sources={r['source'] for r in records}
    report['training_sources']=[r for r in report['training_sources'] if r['file'] in sources]
    quality=report['trajectory']
    quality['per_source']={name:q for name,q in quality['per_source'].items() if name in sources}
    quality['severe_jump_count']=sum(q.get('severe_jump_count',0) for q in quality['per_source'].values())
    quality['usable_continuity']=all(q['usable_continuity'] for q in quality['per_source'].values())
    return report


def camera_groups(rec, records, source_report):
    if rec.num_cameras()==1:return split_cameras_by_source(rec,records)
    groups=source_report.get('camera_groups',{})
    if set(groups)!={r['source'] for r in records} or len(set(groups.values()))!=len(groups):
        raise ValueError('Grouped input is missing its per-recording camera assignment')
    rows={r['name']:r for r in records}
    for im in rec.images.values():
        if im.camera_id!=groups[rows[im.name]['source']]:raise ValueError('Camera group assignment changed')
    return groups


def write_outputs(rec, records, output, groups, source_report, solver, *, phase,
                  source_candidate=None,input_file_sha256=None):
    output=Path(output)
    by_name={im.name:im for im in rec.images.values()}
    statuses=[dict(row,registered=(im is not None and bool(im.has_pose)),
                   support=int(im.num_points3D) if im is not None else 0,
                   camera_id=groups[row['source']])
              for row in records for im in [by_name.get(row['name'])]]
    save_json(output/'frame_status.json',statuses)
    final=output/'sparse/0';final.mkdir(parents=True)
    rec.write(final)
    report=summarize_training_model(rec,records)
    per_source=[]
    for source,ident in groups.items():
        camera=rec.camera(ident)
        images=[im for im in rec.images.values() if im.camera_id==ident and im.has_pose]
        start=solver['initial_focal_px'][str(ident)]
        per_source.append(dict(source=source,camera_id=ident,focal_before_px=start,
            focal_after_px=float(camera.params[0]),focal_change_percent=100*(float(camera.params[0])/start-1),
            principal_point=camera.params[1:].tolist(),registered_views=len(images),
            observations=sum(int(im.num_points3D) for im in images)))
    pipeline_retriangulated=has_retriangulated_structure(source_report)
    report.update(manifest_hash=source_report['manifest_hash'],
        phase='group_'+phase.replace('-','_')+'_complete',solver=solver,camera_groups=groups,
        source_candidate=str(source_candidate) if source_candidate is not None else None,
        input_file_sha256=dict(input_file_sha256 or {}),
        training_partition=source_report.get('training_partition'),
        initialized_from_existing_model=source_report.get('initialized_from_existing_model'),
        initialization_provenance=source_report.get('initialization_provenance'),
        per_recording_intrinsics=per_source,unknown_names=[r['name'] for r in statuses if not r['registered']],
        model_sha256={p.name:digest(p) for p in final.glob('*.bin')},
        frames_sha256=digest(output/'frames.csv'),sources_sha256=digest(output/'sources.csv'),
        frame_status_sha256=digest(output/'frame_status.json'),
        poses_fixed=phase=='focal-only',points_fixed=phase=='focal-only',principal_points_fixed=True,
        original_observations_preserved=True,retriangulation_in_this_stage=False,
        retriangulation_done=pipeline_retriangulated,pipeline_retriangulation_done=pipeline_retriangulated,
        shared_calibration_verified=False,physical_calibration_verified=False,
        navigation_accepted=False,runtime_published=False)
    report.update(dataset_metadata(records))
    usable=solver['is_solution_usable'] and solver['numerically_valid'] and report['numerically_valid']
    if not usable:report['phase']='group_'+phase.replace('-','_')+'_failed'
    save_json(output/('group_intrinsics.json' if usable else 'group_intrinsics_failed.json'),report)
    if not usable:raise RuntimeError('Group calibration candidate failed numerical checks; diagnostics retained')
    return report


def run(candidate,output,*,phase,seconds=300.,iterations=35,threads=4):
    candidate,output=Path(candidate).resolve(),Path(output).resolve()
    if output.is_relative_to(candidate) or candidate.is_relative_to(output):
        raise ValueError('Output must be independent of the control/input candidate')
    if output.exists() and any(output.iterdir()):raise ValueError('Refusing to overwrite prior work')
    opts=group_options(phase=phase,seconds=seconds,iterations=iterations,threads=threads)
    rec,records,source_report,hashes=load_candidate(candidate)
    groups=camera_groups(rec,records,source_report)
    output.mkdir(parents=True,exist_ok=True)
    for name in ('frames.csv','sources.csv'):shutil.copy2(candidate/name,output/name)
    save_json(output/'provenance.json',dict(source_candidate=str(candidate),input_file_sha256=hashes,
        manifest_hash=source_report['manifest_hash'],phase=phase,camera_groups=groups,
        initial_intrinsics={str(i):cam.params.tolist() for i,cam in rec.cameras.items()},
        native_options_text=opts.summary(),database_loaded=False,raw_samples_preserved=len(records),
        filtering_called=False,trajectory_smoothing_called=False,physical_calibration_verified=False,
        input_initialization_provenance=source_report.get('initialization_provenance'),
        training_partition=source_report.get('training_partition'),
        initialized_from_existing_model=source_report.get('initialized_from_existing_model'),
        input_lineage_note='Input model is accepted as declared, never subsetted from a control model. A 16-source evaluation must originate from the independent video7-excluded reconstruction.',
        runtime_published=False,**dataset_metadata(records)))
    solver=solve_grouped_model(rec,records,phase=phase,seconds=seconds,iterations=iterations,threads=threads)
    if any(digest(Path(path))!=sha for path,sha in hashes.items()):
        raise ValueError('Control/input checkpoint changed during optimization')
    report=write_outputs(rec,records,output,groups,source_report,solver,phase=phase,
                         source_candidate=candidate,input_file_sha256=hashes)
    print(json.dumps(dict(phase=report['phase'],registered=report['registered'],
        mean_reprojection_px=report['mean_reprojection_px'],per_recording_intrinsics=report['per_recording_intrinsics']),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=('focal-only','joint'),required=True)
    parser.add_argument('--seconds',type=float,default=300.)
    parser.add_argument('--iterations',type=int,default=35)
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    run(args.input,args.output,phase=args.phase,seconds=args.seconds,iterations=args.iterations,threads=args.threads)


if __name__=='__main__':main()
