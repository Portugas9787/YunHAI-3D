"""Verify feature matches and optical-flow tracks against three-dimensional map points."""
import cv2
import numpy as np
import pycolmap as p


def match(index, qd, ratio):
    idx, squared = index.knnSearch(qd, 2, params=dict(checks=40))
    passing = squared[:,0] < ratio**2 * squared[:,1]
    return [(int(i),int(idx[i,0]),float(squared[i,0])) for i in np.flatnonzero(passing)]


def unique(pairs):
    matches, visited_query, visited_landmarks = [],set(),set()
    for q,track,distance in sorted(pairs,key=lambda p:p[2]):
        if q in visited_query or track in visited_landmarks:
            continue
        visited_query.add(q)
        visited_landmarks.add(track)
        matches.append((q,track))
    return np.asarray(matches,dtype=np.int32).reshape(-1,2)


def estimate(pairs, xy, xyz, camera, split_check=False):
    unique_pairs = unique(pairs)
    n = len(unique_pairs)
    result = dict(valid=0, pairs=n, inliers=0, median_px='', coverage=0, bins=0, inlier_ratio=0)
    if n < 10:
        return result
    query_xy = xy[unique_pairs[:,0]]
    ref_xyz = xyz[unique_pairs[:,1]]
    opts = p.AbsolutePoseEstimationOptions()
    opts.ransac.max_error = 4.0
    opts.ransac.max_num_trials = 3200
    opts.ransac.random_seed = 17
    sol = p.estimate_and_refine_absolute_pose(query_xy,ref_xyz,camera,opts)
    if sol is None:
        return result
    transform = sol["cam_from_world"]
    keep = sol["inlier_mask"]
    query_in, ref_in = query_xy[keep],ref_xyz[keep]
    n_in = len(query_in)
    if n_in < 6:
        return result
    pix_diff = camera.img_from_cam(transform * ref_in) - query_in
    px = np.linalg.norm(pix_diff,axis=1)
    median_px = float(np.median(px))
    area = cv2.contourArea(cv2.convexHull(query_in.astype(np.float32))) / (camera.width*camera.height)
    cells = np.minimum(3,(query_in / [camera.width,camera.height]*4).astype(int))
    bins = len(np.unique(cells[:,0]*4+cells[:,1]))
    valid = n_in>=18 and area>=0.035 and bins>=5 and median_px<=2.5
    rotation = transform.rotation.matrix()
    center = transform.inverse().translation
    result.update(valid=int(valid),inliers=n_in,median_px=median_px,coverage=area,bins=bins,inlier_ratio=n_in/n)
    if valid:
        for pos,key in [(center,'c'),(rotation[2],'f'),(-rotation[1],'u')]:
            for v,axis in zip(pos,'xyz'):
                result[key+axis] = float(v)
        result['_in_pairs']=unique_pairs[keep]
        if split_check:
            # Split by interleaved 40 px cells so duplicate feature orientations
            # at the same query location cannot occur in both estimates.
            cell = np.floor(query_xy/40).astype(int)
            checkerboard = (cell[:,0]+cell[:,1])%2
            halves = [np.flatnonzero(checkerboard==i) for i in (0,1)]
            split_poses=[]
            for inds in halves:
                if len(inds)<8:
                    break
                sub=p.estimate_and_refine_absolute_pose(query_xy[inds],ref_xyz[inds],camera,opts)
                if not sub or sub['num_inliers']<8:
                    break
                split_poses.append(sub["cam_from_world"])
            if len(split_poses)==2:
                left,right=split_poses
                a=left.rotation.matrix();b=right.rotation.matrix()
                angle=np.degrees(np.arccos(np.clip((np.trace(a@b.T)-1)/2,-1,1)))
                dist=float(np.linalg.norm(left.inverse().translation-right.inverse().translation))
                depth=float(np.median((transform*ref_in)[:,2]))
                result.update(split_pos=dist,split_angle_deg=float(angle),split_rel_depth=dist/depth)
            if len(split_poses)!=2 or angle>4 or dist/depth>0.08:
                result['valid']=0
                for key in ['_in_pairs']+[a+b for a in 'cfu' for b in 'xyz']:
                    result.pop(key,None)
    return result


def sample_spatial_tracks(rows,width,height):
    # Anchor tracks are ordered by descriptor distance. Prefer the best few
    # tracks in each image cell and avoid duplicate SIFT orientation positions.
    rows=np.asarray(rows).reshape(-1,5)
    xy=rows[:,:2]
    cells=(xy*[9/width,6/height]).astype(int).tolist()
    rounded=np.rint(xy).astype(int).tolist()
    selected=[]; counts={}; pixels=set()
    for i,(cell_xy,pixel_xy) in enumerate(zip(cells,rounded)):
        cell=tuple(cell_xy)
        pixel=tuple(pixel_xy)
        if pixel in pixels or counts.get(cell,0)>=6:
            continue
        selected.append(i)
        pixels.add(pixel)
        counts[cell]=counts.get(cell,0)+1
    return rows[selected]


def _refine_tracked_pose(camera, tracks, prior):
    if prior is None or len(tracks) < 45:
        return None
    center, front, up = (np.array([prior[tag+axis] for axis in 'xyz']) for tag in 'cfu')
    rotation = np.stack((np.cross(front, up), -up, front))
    initial = p.Rigid3d(p.Rotation3d(rotation), -rotation @ center)
    points = tracks[:, :2]
    world = tracks[:, 2:]
    xyz = initial * world
    error = np.linalg.norm(camera.img_from_cam(xyz) - points, axis=1)
    inliers = (xyz[:, 2] > 0) & (error <= 5.)
    minimum = max(36, int(np.ceil(.78*len(tracks))))
    if inliers.sum() < minimum:
        return None
    refined = p.refine_absolute_pose(initial, points, world, inliers, camera,
                                    p.AbsolutePoseRefinementOptions(max_num_iterations=8))
    if not refined:
        return None
    transform = refined['cam_from_world']
    xyz = transform * world
    error = np.linalg.norm(camera.img_from_cam(xyz) - points, axis=1)
    inliers = (xyz[:, 2] > 0) & (error <= 3.3)
    if inliers.sum() < minimum:
        return None
    return transform, tracks[inliers]


def pose(camera,tracks, *, prior=None):
    if len(tracks)<14:
        return None,np.empty((0,5))
    tracked = _refine_tracked_pose(camera, tracks, prior)
    if tracked is None:
        opts=p.AbsolutePoseEstimationOptions()
        opts.ransac.max_error=3.3;opts.ransac.random_seed=7
        sol=p.estimate_and_refine_absolute_pose(tracks[:,:2],tracks[:,2:],camera,opts)
        if sol is None or sol['num_inliers']<14:
            return None,np.empty((0,5))
        transform,good=sol['cam_from_world'],tracks[sol['inlier_mask']]
    else:
        transform,good=tracked
    hull=cv2.contourArea(cv2.convexHull(good[:,:2].astype(np.float32)))/(camera.width*camera.height)
    cells=(good[:,:2]/[camera.width,camera.height]*4).astype(int)
    bins=len(np.unique(cells[:,0]*4+cells[:,1]))
    if hull<0.035 or bins<5:
        if tracked is not None:
            return pose(camera,tracks)
        return None,np.empty((0,5))
    reproj=camera.img_from_cam(transform*good[:,2:])-good[:,:2]
    err=float(np.median(np.linalg.norm(reproj,axis=1)))
    if err>2.2:
        if tracked is not None:
            return pose(camera,tracks)
        return None,np.empty((0,5))
    R=transform.rotation.matrix()
    row=dict(valid=1,inliers=len(good),median_px=err,coverage=hull,bins=bins,
             inlier_ratio=len(good)/len(tracks),pairs=len(tracks),method='LK+map-PnP')
    for coords,tag in [(transform.inverse().translation,'c'),(R[2],'f'),(-R[1],'u')]:
        row.update({tag+axis:val for axis,val in zip('xyz',coords)})
    return row,good
