"""Recheck the repeated-desk turn with references from its verified map location."""

import av
import cv2
import numpy as np

from prepare_sample8_video11_views import BASE, OUT, ROOT, BASIS, ORIGIN, UP, fit, load, save
from phone_pair_tools.map_store import read_map
from tracker.online import NativeMatcher, resize_for_map
from tracker.pose_estimation import match


def bounds(t):
    return 32.3 <= t <= 38. or 45.2 <= t <= 51.


def attach(sample, poses, query_xy, raw, matcher, supplement):
    idx, t = sample['frame'], sample['time']
    left, right = [(max if side == -1 else min)(
                    (p for p in poses if (p.get('inliers',0)>=65 and
                                          (p['time']-t)*side>0 and p['xy'][0]>.5)),
                    key=lambda p:p['time']) for side in (-1,1)]
    prior_weight = (t-left['time'])/(right['time']-left['time'])
    interp = lambda field: (1-prior_weight)*np.asarray(left[field])+prior_weight*np.asarray(right[field])
    center = interp('center')
    forward = np.asarray(sample['forward']) if sample['valid'] else interp('forward')
    down = -np.asarray(sample['up']) if sample['valid'] else -interp('up')
    forward /= np.linalg.norm(forward)
    cross = np.cross(down,forward)
    cross /= np.linalg.norm(cross)
    rotation = np.array([cross,np.cross(forward,cross),forward])
    prior, forwards, depths = matcher.local_views
    positions = np.linalg.norm(prior-center,axis=1)/depths
    angles = 1-forwards@forward
    views = np.argsort(positions+.65*angles)[:26]

    def local(rows):
        if not rows:
            return []
        array = np.array(rows)
        q, ids = array[:,:2].astype(int).T
        co = (matcher.xyz[ids]-center)@rotation.T
        front = np.flatnonzero(co[:,2]>.07)
        if len(front)==0:
            return []
        pred_xy = matcher.camera.img_from_cam(co[front])
        err = np.linalg.norm(pred_xy-query_xy[q[front]],axis=1)
        projected = np.zeros(len(rows),dtype=bool)
        projected[front[err<147.]] = True
        return [row for row, yes in zip(rows,projected) if yes]

    extras, extra_ids = supplement
    readings = [local(match(matcher.flann,raw,.85)),
                local([(q,int(extra_ids[i]),d) for q,i,d in match(extras,raw,.86)])]
    for view in views:
        ids = matcher.refs[view][1]
        readings.append(local([(q,int(ids[j]),d) for q,j,d in match(matcher.ref_index(view),raw,.85)]))
    size = sorted(readings,key=len,reverse=True)
    alternatives = [*size[:8], sum(size[:4],[]),sum(size[:8],[]),sum(size[:15],[]),sum(size,[])]
    best = None
    for pairs in alternatives:
        solved = fit(pairs,query_xy,matcher.xyz,matcher.camera)
        if solved is None:
            continue
        xyz = np.array([solved['c'+a] for a in 'xyz'])
        if np.linalg.norm(xyz-center) > .37:
            continue
        if best is None or solved['inliers']>best['inliers']:
            best = solved
        if best['inliers']>=95:
            break
    if best is None:
        return None
    inliers = best['_in_pairs']
    xyz = [best['c'+a] for a in 'xyz']
    view = dict(frame=idx,time=t,valid=True,center=xyz,xy=(BASIS@(xyz-ORIGIN)).tolist(),
                height=float(UP@(xyz-ORIGIN)),forward=[best['f'+a] for a in 'xyz'],
                up=[best['u'+a] for a in 'xyz'],inliers=best['inliers'],median_px=best['median_px'],
                bins=best['bins'],method='position-verified frozen map',world_indices=inliers[:,1].tolist())
    return view,inliers


def run():
    cv2.setNumThreads(1)
    cv2.setRNGSeed(81)
    source = 'route_sample8'
    data = load(OUT/f'{source}_poses.json')
    poses = data['frames']
    chosen = {v['frame']:v for v in poses if bounds(v['time'])}
    validated_seeds = {v['frame'] for v in poses if v['valid'] and v['xy'][0]>.55 and 27 < v['time'] < 53}
    old = np.load(OUT/f'{source}_features.npz',allow_pickle=False)
    include = np.isin(old['frame_ids'],list(validated_seeds))
    desc = np.ascontiguousarray(old['desc'][include],dtype=np.float32)
    extra_ids = old['world_indices'][include]
    supplement = cv2.flann_Index(desc,dict(algorithm=1,trees=4)),extra_ids
    reference = read_map(BASE)
    matcher = NativeMatcher(BASE,reference.model,octave=-1,features=4200)
    new_views, frame_ids, world_ids, descriptions = {},[],[],[]
    with av.open(str(ROOT/'videos/route_sample8.mp4')) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_count=2
        targets=iter(chosen.values())
        target=next(targets,None)
        for i,frame in enumerate(clip.decode(stream)):
            if target is None:
                break
            if i < target['frame']:
                continue
            if i != target['frame']:
                raise RuntimeError('Fixed extraction timeline no longer matches the video')
            gray = resize_for_map(frame.reformat(format='gray').to_ndarray(),
                                  matcher.camera.width,matcher.camera.height)
            kp,sift = matcher.sift.extract(np.ascontiguousarray(gray))
            raw = np.ascontiguousarray(sift*512,dtype=np.float32)
            answer = attach(target,poses,kp[:,:2],raw,matcher,supplement) if len(kp)>=24 else None
            if answer is not None:
                view, hits = answer
                if not target['valid'] or target['xy'][0]<.5 or view['inliers']>target['inliers']:
                    new_views[i]=view
                    seen = {}
                    for q,j in hits:
                        x,y = kp[q,:2]
                        cell = int(10*x/matcher.camera.width),int(6*y/matcher.camera.height)
                        seen.setdefault(cell,[]).append((q,j))
                    selected=[bucket[level] for level in range(5) for bucket in seen.values()
                              if len(bucket)>level][:160]
                    for q,j in selected:
                        frame_ids.append(i)
                        world_ids.append(j)
                        descriptions.append(np.rint(raw[q]).clip(0,255).astype('uint8'))
            print(round(target['time'],3),target.get('inliers'),target.get('xy'),
                  (answer[0]['inliers'],answer[0]['xy']) if answer else None,flush=True)
            target=next(targets,None)

    ambiguous = {i for i,v in chosen.items() if v['valid'] and v['xy'][0]<.5}
    updated = dict(data,registration_review=dict(quarantined_frames=sorted(ambiguous),
                   remeasured_frames=sorted(new_views)))
    updated['frames'] = [new_views.get(v['frame'],
                         dict(frame=v['frame'],time=v['time'],valid=False) if v['frame'] in ambiguous else v)
                         for v in poses]
    keep = ~np.isin(old['frame_ids'],list(ambiguous | new_views.keys()))
    np.savez_compressed(OUT/f'{source}_reviewed_features.npz',
                        frame_ids=np.r_[old['frame_ids'][keep],np.asarray(frame_ids,dtype=np.int32)],
                        world_indices=np.r_[old['world_indices'][keep],np.asarray(world_ids,dtype=np.int32)],
                        desc=np.vstack((old['desc'][keep],np.asarray(descriptions,dtype=np.uint8).reshape(-1,128))))
    save(OUT/f'{source}_reviewed_poses.json',updated)
    print('sample8 review',updated['registration_review'],flush=True)


if __name__ == '__main__':
    run()

