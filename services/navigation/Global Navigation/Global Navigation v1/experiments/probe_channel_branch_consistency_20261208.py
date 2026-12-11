"""Fit the SAME sample6 image separately to each old eastern-aisle landmark bank.

This avoids treating lateral camera walks as map errors: consistent geometry should
let both banks localize a common image compatibly. Weak/planar fits remain diagnostics.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pycolmap as pc
from build_channel_map_20261208 import RAW, ROOT, checked_inputs, readonly, save_json, digest

# Baseline intervals covering the disputed east run, fixed before candidate fitting.
REFERENCE_WINDOWS={'route_sample1.mp4':(147.,160.), 'route_sample5.mp4':(48.,63.),
                   'route_sample2.mp4':(54.,67.), 'route_sample3.mp4':(77.,92.)}


def fit_bank(rec, database, query, pairs, group, source_by_id):
    chosen_refs=[p for p in pairs if source_by_id.get(p[1]) in group]
    votes=defaultdict(Counter)
    for _,ref,pid,reverse in sorted(chosen_refs,reverse=True)[:18]:
        im=rec.image(ref)
        n,c,data=database.execute('SELECT rows,cols,data FROM two_view_geometries WHERE pair_id=?',(pid,)).fetchone()
        matches=np.frombuffer(data,np.uint32).reshape(n,c)
        if reverse: matches=matches[:,::-1]
        for qi,ri in matches:
            point=im.points2D[int(ri)]
            if point.has_point3D():
                world=rec.point3D(point.point3D_id)
                if world.track.length()>=3 and 0<=world.error<=2.5:
                    votes[int(qi)][point.point3D_id]+=1
    candidates=[]
    for qi,options in votes.items():
        ranked=options.most_common(2)
        if ranked[0][1]>=2 and (len(ranked)==1 or ranked[0][1]>ranked[1][1]):
            candidates.append((ranked[0][1],qi,ranked[0][0]))
    kept,used=[],set()
    for _,qi,pid in sorted(candidates,reverse=True):
        if pid not in used: kept.append((qi,pid));used.add(pid)
    report=dict(correspondences=len(kept),reference_pairs=len(chosen_refs),fit=None,
                selected_point_ids=[int(p) for _,p in kept],
                query_containing_track_correspondences=sum(any(e.image_id==query for e in rec.point3D(p).track.elements) for _,p in kept))
    if len(kept)<30: return report
    n,c,data=database.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?',(query,)).fetchone()
    kp=np.frombuffer(data,np.float32).reshape(n,c)[:,:2]
    xy=np.array([kp[qi] for qi,p in kept],float)
    xyz=np.array([rec.point3D(p).xyz for qi,p in kept],float)
    template=next(iter(rec.cameras.values()))
    camera=pc.Camera(model=template.model,width=template.width,height=template.height,params=template.params.copy())
    opts=pc.AbsolutePoseEstimationOptions();opts.estimate_focal_length=False
    opts.ransac.max_error=3.;opts.ransac.max_num_trials=2000;opts.ransac.min_num_trials=50
    opts.ransac.random_seed=71;opts.ransac.num_threads=1
    refine=pc.AbsolutePoseRefinementOptions();refine.refine_focal_length=False
    result=pc.estimate_and_refine_absolute_pose(xy,xyz,camera,opts,refine)
    if result:
        mask=np.asarray(result['inlier_mask'],bool);pose=result['cam_from_world']
        error=np.linalg.norm(camera.img_from_cam(pose*xyz)-xy,axis=1)
        report['fit']=dict(center=pose.inverse().translation.tolist(),rotation=pose.rotation.matrix().tolist(),
            inliers=int(mask.sum()),median_reprojection_px=float(np.median(error[mask])),
            inlier_fraction=float(mask.mean()),image_span=(np.ptp(xy[mask],axis=0)/[camera.width,camera.height]).tolist(),
            inlier_point_ids=[int(p) for (_,p),is_inlier in zip(kept,mask) if is_inlier])
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    info,rows=checked_inputs()
    rec=pc.Reconstruction(args.model)
    names={r['name']:r for r in rows}
    sources={i:names[im.name]['source'] for i,im in rec.images.items() if im.has_pose
             and names[im.name]['source'] in REFERENCE_WINDOWS
             and REFERENCE_WINDOWS[names[im.name]['source']][0] <= names[im.name]['time'] <= REFERENCE_WINDOWS[names[im.name]['source']][1]}
    selected,last=[],-100.
    for row in rows:
        if row['source']=='route_sample6.mp4' and row['time']-last>=4.:
            selected.append(row);last=row['time']
    reports=[]
    with readonly(RAW/'database.db') as db:
        ids={name:i for i,name in db.execute('SELECT image_id,name FROM images')}
        wanted={ids[r['name']] for r in selected}
        pairs=defaultdict(list)
        for pid,n in db.execute('SELECT pair_id,rows FROM two_view_geometries WHERE rows>=24'):
            a,b=divmod(pid,2147483647)
            if a in wanted and b in sources: pairs[a].append((n,b,pid,False))
            if b in wanted and a in sources: pairs[b].append((n,a,pid,True))
        for row in selected:
            query=ids[row['name']]
            a=fit_bank(rec,db,query,pairs[query],{'route_sample1.mp4','route_sample5.mp4'},sources)
            b=fit_bank(rec,db,query,pairs[query],{'route_sample2.mp4','route_sample3.mp4'},sources)
            result=dict(name=row['name'],time_s=row['time'],inner_bank=a,outer_bank=b)
            overlap=set(a['selected_point_ids']) & set(b['selected_point_ids'])
            result['shared_bank_landmarks']=len(overlap)
            result['shared_bank_fraction_of_smaller']=len(overlap)/max(1,min(len(a['selected_point_ids']),len(b['selected_point_ids'])))
            result['query_is_a_fitted_track_observation']=bool(a['query_containing_track_correspondences'] or b['query_containing_track_correspondences'])
            if a['fit'] and b['fit']:
                fa,fb=a['fit'],b['fit']
                result['center_disagreement']=float(np.linalg.norm(np.array(fa['center'])-fb['center']))
                result['rotation_disagreement_deg']=float(np.degrees(np.arccos(np.clip((np.trace(np.array(fa['rotation'])@np.array(fb['rotation']).T)-1)/2,-1,1))))
                result['both_supported']=all(f['inliers']>=50 and min(f['image_span'])>=.25 for f in (fa,fb))
                result['shared_bank_inlier_landmarks']=len(set(fa['inlier_point_ids']) & set(fb['inlier_point_ids']))
            reports.append(result)
    comparable=[r for r in reports if r.get('both_supported')]
    out=dict(model=str(args.model),model_images_sha256=digest(args.model/'images.bin'),
        held_out_sources=info['held_out_sources'],training_query='route_sample6.mp4',queries=reports,
        baseline_reference_windows_s=REFERENCE_WINDOWS,
        both_supported_queries=len(comparable),
        center_disagreement_p50_p95=np.percentile([r['center_disagreement'] for r in comparable],[50,95]).tolist() if comparable else None,
        limitation='Internal shared-landmark consistency only. Banks may share the same 3D points; the joint model can contain this sample6 query in fitted tracks. Overlap/self-support counts are explicit, and low disagreement is NOT independent accuracy evidence. Planar ambiguity, weak overlap and lateral motion remain possible. No parameters/poses modified.')
    save_json(args.output,out)
    print({k:v for k,v in out.items() if k!='queries'})


if __name__=='__main__': main()
