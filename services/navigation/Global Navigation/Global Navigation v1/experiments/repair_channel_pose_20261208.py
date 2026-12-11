"""Re-estimate the isolated post-BA outlier from verified 2D–3D correspondences.

No interpolation, point motion, neighbor-pose change, deletion, or gate relaxation.
"""
import argparse
import numpy as np
import pycolmap as pc
from build_channel_map_20261208 import (WORK, RAW, BASE, checked_inputs, load, digest, model_hashes,
    cache_from_disposable_copy, write_model)
from reregister_positioning_20261203 import reregister_targets
from audit_channel_aisle_20261208 import read_runtime_centers


def residuals(rec, image):
    points=[p for p in image.points2D if p.has_point3D()]
    xyz=np.array([rec.point3D(p.point3D_id).xyz for p in points])
    xy=np.array([p.xy for p in points])
    camera_xyz=image.cam_from_world()*xyz
    error=np.linalg.norm(rec.camera(image.camera_id).img_from_cam(camera_xyz)-xy,axis=1)
    good=np.isfinite(error)
    return dict(observations=len(points),positive_depth=int(np.sum(camera_xyz[:,2]>0)),
                median_px=float(np.median(error[good])),p95_px=float(np.percentile(error[good],95)))


def main(window=False):
    info,rows=checked_inputs()
    source,target=WORK/'candidates/joint',WORK/('candidates/joint_window_relocalized' if window else 'candidates/joint_relocalized')
    previous=load(source/'completed.json')
    if model_hashes(source/'sparse/0') != previous['model_sha256']:
        raise ValueError('Completed BA checkpoint changed')
    if previous['manifest_hash'] != info['manifest_hash'] or digest(RAW/'database.db') != previous['training_database_sha256']:
        raise ValueError('BA and training database identities differ')
    if target.exists(): raise FileExistsError('Keep previous repair attempt')
    target.mkdir(parents=True)
    rec=pc.Reconstruction(source/'sparse/0')
    names=['r001548.jpg','r001554.jpg','r001560.jpg'] if window else ['r001554.jpg']
    targets=[]
    before_residuals={}
    for name in names:
        image=rec.find_image_with_name(name)
        if image is None or not image.has_pose: raise ValueError('Expected actual registered outlier neighborhood')
        targets.append(dict(name=name,reason='fixed three-frame post-BA outlier window; each PnP tried once' if window else 'single shared middle frame of both post-BA severe jumps',pre_support=int(image.num_points3D)))
        before_residuals[name]=residuals(rec,image)
    cache,evidence=cache_from_disposable_copy(RAW/'database.db',target/'database.db',{r['name'] for r in rows})
    results=reregister_targets(rec,cache,targets)
    for result in results:
        result['residuals_before']=before_residuals[result['name']]
        if result['success']:result['residuals_after']=residuals(rec,rec.find_image_with_name(result['name']))
    rec.update_point_3d_errors()
    original=read_runtime_centers(BASE/'sparse/0/images.bin')
    moves=[float(np.linalg.norm(im.projection_center()-original[im.name])) for im in rec.images.values() if im.has_pose and im.name in original]
    succeeded=all(r['success'] for r in results)
    report=write_model(rec,target,info,rows,
        phase='joint_bundle_adjusted_reregistered' if succeeded else 'joint_reregistration_failed',
        parent_completion_sha256=digest(source/'completed.json'), parent_model_sha256=previous['model_sha256'],
        solver=previous['solver'],all_poses_free_except_gauge=True,focal_length_fixed=True,
        training_database_sha256=previous['training_database_sha256'],matching_complete_sha256=previous['matching_complete_sha256'],
        old_camera_displacement_p50_p95_max=np.percentile(moves,[50,95,100]).tolist(),
        post_ba_native_registration=results,native_database_copy=evidence,
        post_ba_policy='Declared isolated-outlier target frame(s) are each re-estimated once by native RANSAC PnP; every non-target camera and surviving point is asserted unchanged by reregister_targets')
    if not succeeded or not report['numerically_valid'] or not report['trajectory']['usable_continuity']:
        raise ValueError('Native repair did not pass full continuity/numerical screening')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--window',action='store_true')
    main(parser.parse_args().window)
