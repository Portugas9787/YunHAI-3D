"""Read-only sample6 focal consistency probe using existing training landmarks."""
from collections import Counter, defaultdict
import json
import numpy as np
import pycolmap as pc
from build_channel_map_20261208 import RAW, ANCHOR, ROOT, checked_inputs, readonly, save_json


def main():
    info, rows = checked_inputs()
    rec = pc.Reconstruction(ANCHOR)
    old = {im.image_id: im for im in rec.images.values() if im.has_pose}
    selected, last = [], -100.
    for row in rows:
        if row['source'] == 'route_sample6.mp4' and row['time']-last >= 8.:
            selected.append(row)
            last = row['time']
    stable = {pid for pid,p in rec.points3D.items() if p.track.length() >= 3 and 0 <= p.error <= 2.}
    trials = []
    with readonly(RAW / 'database.db') as db:
        ids = {name: ident for ident,name in db.execute('SELECT image_id,name FROM images')}
        wanted = {ids[r['name']] for r in selected}
        pairs = defaultdict(list)
        for pid,n in db.execute('SELECT pair_id,rows FROM two_view_geometries WHERE rows>=24'):
            a,b = divmod(pid,2147483647)
            if a in wanted and b in old: pairs[a].append((n,b,pid,False))
            if b in wanted and a in old: pairs[b].append((n,a,pid,True))
        for row in selected:
            query = ids[row['name']]
            votes = defaultdict(Counter)
            for _,ref,pid,reverse in sorted(pairs[query],reverse=True)[:16]:
                n,c,data = db.execute('SELECT rows,cols,data FROM two_view_geometries WHERE pair_id=?',(pid,)).fetchone()
                matches = np.frombuffer(data,np.uint32).reshape(n,c)
                if reverse: matches=matches[:,::-1]
                for qi,ri in matches:
                    p=old[ref].points2D[int(ri)].point3D_id
                    if p in stable: votes[int(qi)][p] += 1
            chosen=[]
            for qi,counts in votes.items():
                ranked=counts.most_common(2)
                if ranked[0][1]>=2 and (len(ranked)==1 or ranked[0][1]>ranked[1][1]):
                    chosen.append((ranked[0][1],qi,ranked[0][0]))
            kept,used=[],set()
            for _,qi,p in sorted(chosen,reverse=True):
                if p not in used: kept.append((qi,p));used.add(p)
            trial=dict(name=row['name'],time_s=row['time'],correspondences=len(kept),fits={})
            if len(kept)>=30:
                n,c,data=db.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?',(query,)).fetchone()
                points=np.frombuffer(data,np.float32).reshape(n,c)[:,:2]
                xy=np.array([points[q] for q,p in kept],float)
                xyz=np.array([rec.point3D(p).xyz for q,p in kept],float)
                template=next(iter(rec.cameras.values()))
                for fitted in (False,True):
                    camera=pc.Camera(model=template.model,width=template.width,height=template.height,params=template.params.copy())
                    est=pc.AbsolutePoseEstimationOptions();est.estimate_focal_length=fitted
                    est.ransac.max_error=3.;est.ransac.min_num_trials=50;est.ransac.max_num_trials=2000
                    est.ransac.random_seed=71;est.ransac.num_threads=1
                    ref=pc.AbsolutePoseRefinementOptions();ref.refine_focal_length=fitted
                    result=pc.estimate_and_refine_absolute_pose(xy,xyz,camera,est,ref)
                    if result:
                        mask=np.asarray(result['inlier_mask'],bool)
                        error=np.linalg.norm(camera.img_from_cam(result['cam_from_world']*xyz)-xy,axis=1)
                        trial['fits']['fitted' if fitted else 'fixed']=dict(focal_px=float(camera.params[0]),
                            inliers=int(mask.sum()),median_reprojection_px=float(np.median(error[mask])),
                            inlier_image_span=(np.ptp(xy[mask],axis=0)/[camera.width,camera.height]).tolist())
            trials.append(trial)
    values=[r['fits']['fitted']['focal_px'] for r in trials if 'fitted' in r['fits']
            and r['fits']['fitted']['inliers']>=50 and min(r['fits']['fitted']['inlier_image_span'])>=.25]
    report=dict(training_source='route_sample6.mp4',held_out_sources=info['held_out_sources'],
                fixed_prior_px=856.7547169811321,well_supported_queries=len(values),
                fitted_focal_p10_p50_p90=np.percentile(values,[10,50,90]).tolist() if values else None,
                queries=trials,parameter_changes=False,
                limitation='A fixed old-map consistency diagnostic, not physical camera calibration; query-camera prior is untouched.')
    save_json(ROOT/'results/channel_navigation_20261208/sample6_calibration.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='queries'},indent=2))


if __name__=='__main__': main()
