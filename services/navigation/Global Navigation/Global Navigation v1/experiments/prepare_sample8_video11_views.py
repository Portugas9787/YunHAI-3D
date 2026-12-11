"""Register incrementally captured RGB views against the frozen landmark geometry."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from extend_sample7_map import digest, load, save
from phone_pair_tools.map_store import read_map
from tracker.online import NativeMatcher, resize_for_map
from tracker.pose_estimation import estimate, match
from tracker.supplemental_sift import SupplementalMatcher

BASE = ROOT / 'map/channel_navigation_sample7_door_20261209'
OUT = ROOT / 'results/route_sample8_video11_map_20261210'
LAYOUT = load(BASE / 'coordinates.json')
ORIGIN = np.array(LAYOUT['origin'])
BASIS = np.array(LAYOUT['basis'])
UP = np.array(LAYOUT['vertical']['world_up'])


def fit(candidates, pixels, xyz, camera):
    if len(candidates) < 24:
        return None
    fit = estimate(candidates, pixels, xyz, camera, split_check=True)
    if fit['valid'] and fit['inliers'] >= 24 and fit['median_px'] <= 2.0:
        return fit
    return None


def collect(source, interval):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(81)
    reference = read_map(BASE)
    matcher = NativeMatcher(BASE, reference.model, octave=-1, features=4200)
    supplemental = SupplementalMatcher(BASE/'supplemental.npz', BASE, matcher.camera)
    center, forward, depth = matcher.local_views
    labels = np.load(ROOT/'results/route_sample7_map_20261209/frozen_landmark_ids.npy')
    assert len(labels) == len(matcher.xyz)
    sorted_ids = np.argsort(labels)
    with np.load(BASE/'supplemental.npz', allow_pickle=False) as bank:
        supplemental_labels = np.unique(bank['landmark_ids'])
    locations = np.minimum(np.searchsorted(labels[sorted_ids], supplemental_labels), len(labels)-1)
    bank_to_world = sorted_ids[locations]
    pairs_available = ((labels[bank_to_world] == supplemental_labels)
                       & np.all(np.isclose(matcher.xyz[bank_to_world], supplemental.xyz, rtol=0, atol=1e-6), axis=1))
    poses, world_ids, descriptors, frame_ids = [], [], [], []
    last_pose = None
    next_time = 0.
    source_digest = digest(source)
    with av.open(str(source)) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_count = 2
        for i, frame in enumerate(clip.decode(stream)):
            if frame.time + .001 < next_time:
                continue
            next_time += interval
            gray = resize_for_map(frame.reformat(format='gray').to_ndarray(),
                                  matcher.camera.width, matcher.camera.height)
            kp, desc = matcher.sift.extract(np.ascontiguousarray(gray))
            if len(kp) < 24:
                poses.append(dict(frame=i,time=frame.time,valid=False))
                continue
            pixels = kp[:,:2]
            raw = np.ascontiguousarray(desc*512, dtype=np.float32)
            pairs = match(matcher.flann, raw, .82)
            fit_result = fit(pairs, pixels, matcher.xyz, matcher.camera)
            method = 'native global'
            if fit_result is None or fit_result['inliers'] < 45:
                votes = np.bincount([j for _,j,_ in pairs], minlength=len(matcher.xyz))
                scores = np.fromiter((votes[ids].sum() for _, ids, _ in matcher.refs), float)
                candidates = list(np.argsort(-scores)[:8])
                if last_pose and frame.time-last_pose['time'] < 1.5:
                    gap = np.linalg.norm(center-last_pose['center'],axis=1)
                    scores = gap/depth + .8*(1-forward@last_pose['forward'])
                    candidates = list(dict.fromkeys([*candidates,*np.argsort(scores)[:8]]))
                votes_by_view = []
                for view in candidates:
                    ids = matcher.refs[view][1]
                    local = [(q,int(ids[j]),d) for q,j,d in match(matcher.ref_index(view),raw,.83)]
                    votes_by_view.append(local)
                indices, d = supplemental.flann.knnSearch(raw, 8, params=dict(checks=64))
                mapped = supplemental.landmarks[indices]
                different = mapped != mapped[:,:1]
                runner = d[np.arange(len(d)),different.argmax(axis=1)]
                accepted = np.flatnonzero(different.any(axis=1)&(d[:,0]<.82**2*runner))
                extra = [(int(q), int(bank_to_world[mapped[q,0]]), float(d[q,0])) for q in accepted if pairs_available[mapped[q,0]]]
                merged = [*pairs, *extra]
                for local in sorted(votes_by_view, key=len, reverse=True)[:4]:
                    merged.extend(local)
                alternatives = ((merged, 'native pooled'), (extra,'supplemental'),
                                *((local,'native view') for local in sorted(votes_by_view,key=len,reverse=True)[:4]))
                for found, name in alternatives:
                    trial = fit(found, pixels, matcher.xyz, matcher.camera)
                    if trial is not None and (fit_result is None or trial['inliers'] > fit_result['inliers']):
                        fit_result, method = trial, name
                    if fit_result is not None and fit_result['inliers'] >= 70:
                        break
            item = dict(frame=i,time=frame.time,valid=fit_result is not None)
            if fit_result is not None:
                hit = fit_result.pop('_in_pairs')
                xyz = [fit_result['c'+a] for a in 'xyz']
                item.update(center=xyz,xy=(BASIS@(xyz-ORIGIN)).tolist(),
                            height=float(UP@(xyz-ORIGIN)),forward=[fit_result['f'+a] for a in 'xyz'],
                            up=[fit_result['u'+a] for a in 'xyz'],inliers=fit_result['inliers'],
                            median_px=fit_result['median_px'],bins=fit_result['bins'],
                            method=method,world_indices=hit[:,1].tolist())
                cells = defaultdict(list)
                for q, j in hit:
                    x,y = pixels[q]
                    cells[int(10*x/matcher.camera.width), int(6*y/matcher.camera.height)].append((q,j))
                spatial = [hits[level] for level in range(5) for hits in cells.values()
                           if len(hits)>level][:160]
                for q,j in spatial:
                    frame_ids.append(i)
                    world_ids.append(j)
                    descriptors.append(np.rint(raw[q]).clip(0,255).astype('uint8'))
                last_pose = item
            poses.append(item)
            if len(poses) % 12 == 1:
                print(source.name, round(frame.time,2), sum(p['valid'] for p in poses),
                      len(poses), item.get('inliers'), item.get('xy'),flush=True)
    np.savez_compressed(OUT/f'{source.stem}_features.npz', frame_ids=np.asarray(frame_ids,dtype=np.int32),
                        world_indices=np.asarray(world_ids,dtype=np.int32),
                        desc=np.asarray(descriptors,dtype=np.uint8).reshape(-1,128))
    save(OUT/f'{source.stem}_poses.json',
         dict(source=source.name,source_sha256=source_digest,base=BASE.name,
              frozen_sha256=digest(BASE/'frozen.json'),interval=interval,frames=poses))
    print(source.name,sum(p['valid'] for p in poses),len(poses),len(descriptors),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['route_sample8','video11'])
    parser.add_argument('--interval',type=float,default=.3)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    collect(ROOT/'videos'/f'{args.source}.mp4',args.interval)



