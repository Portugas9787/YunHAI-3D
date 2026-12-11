"""Probe ephemeral landmarks using RGB frames and earlier map-localized poses."""
import argparse
from collections import deque
import csv
from itertools import combinations
import json
from pathlib import Path
import sys

import av
from av.video.reformatter import VideoReformatter
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from tracker.map_search import components
from tracker.navigation_assets import resolve_query_camera
from tracker.online import consistent, split_support, tracking_gray
from tracker.pose_estimation import pose


def triangulate_local(camera, projections, centers, observations):
    """Validate points against every independently map-localized observing view."""
    world = np.full((observations.shape[1], 3), np.nan)
    visible = np.isfinite(observations).all(axis=2)
    usable = visible.sum(axis=0) >= 3
    if not usable.any():
        return world
    rays = np.full_like(observations, np.nan)
    rays[visible] = camera.cam_from_img(observations[visible])
    pairs = sorted(combinations(range(len(centers)), 2),
                   key=lambda ab: -np.linalg.norm(centers[ab[0]]-centers[ab[1]]))
    for a, b in pairs:
        if np.linalg.norm(centers[a]-centers[b]) < 1e-6:
            break
        ids = np.flatnonzero(usable & visible[a] & visible[b] & ~np.isfinite(world[:,0]))
        if not len(ids):
            continue
        homogeneous = cv2.triangulatePoints(projections[a], projections[b], rays[a,ids].T, rays[b,ids].T).T
        with np.errstate(invalid='ignore', divide='ignore'):
            xyz = homogeneous[:,:3] / homogeneous[:,3:4]
            va, vb = xyz-centers[a], xyz-centers[b]
            dot = (va*vb).sum(axis=1)/(np.linalg.norm(va,axis=1)*np.linalg.norm(vb,axis=1))
        keep = np.isfinite(xyz).all(axis=1) & (dot <= np.cos(np.deg2rad(2.)))
        for k, projection in enumerate(projections):
            measured = np.flatnonzero(visible[k,ids] & keep)
            if not len(measured):
                continue
            co = xyz[measured] @ projection[:,:3].T + projection[:,3]
            errors = np.linalg.norm(camera.img_from_cam(co)-observations[k,ids[measured]], axis=1)
            keep[measured] = (co[:,2] > 0) & (errors <= 2.3)
        world[ids[keep]] = xyz[keep]
    return world


class LocalLandmarks:
    """Track a bounded set of recent corners without changing the static map."""

    capacity = 170
    lifetime = 3.5

    def __init__(self, camera):
        self.camera = camera
        self.previous = None
        self.last_frame = -np.inf
        self.last_keyframe = -np.inf
        self.last_map = -np.inf
        self.pixels = np.empty((0,2), np.float32)
        self.points = np.empty((0,3), np.float64)
        self.views = deque(maxlen=6)

    def _flow(self, gray):
        points = self.pixels.reshape(-1, 1, 2)
        moved, forward, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, points, None,
                                                   winSize=(17,17), maxLevel=2)
        back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous, moved, None,
                                                  winSize=(17,17), maxLevel=2)
        moved = moved.reshape(-1,2)
        h,w = gray.shape
        keep = (forward.ravel() > 0) & (backward.ravel() > 0)
        keep &= np.linalg.norm(back.reshape(-1,2)-self.pixels,axis=1) <= .8
        keep &= ((moved >= 5) & (moved < [w-5,h-5])).all(axis=1)
        self.pixels, self.points = moved[keep], self.points[keep]
        self.views = deque(((P,c,xy[keep]) for P,c,xy in self.views),maxlen=6)

    def _record_view(self, gray, row, time):
        # Replenish while a known map pose is available so every corner will
        # still need future tracked observations before getting any depth.
        available = self.capacity - len(self.pixels)
        if available >= 20:
            mask = np.full_like(gray, 255)
            for x,y in np.rint(self.pixels).astype(int):
                cv2.circle(mask,(int(x),int(y)),8,0,-1)
            new = cv2.goodFeaturesToTrack(gray,available,.012,8,mask=mask)
            if new is not None:
                new = new.reshape(-1,2)
                self.pixels = np.vstack((self.pixels,new))
                self.points = np.vstack((self.points,np.full((len(new),3),np.nan)))
                self.views = deque(((P,c,np.vstack((xy,np.full((len(new),2),np.nan))))
                                    for P,c,xy in self.views),maxlen=6)
        center, rotation = components(row)
        projection = np.column_stack((rotation, -rotation @ center))
        xy = (self.pixels + .5)*2
        known = np.flatnonzero(np.isfinite(self.points).all(axis=1))
        if len(known):
            co = (self.points[known]-center) @ rotation.T
            error = np.linalg.norm(self.camera.img_from_cam(co)-xy[known],axis=1)
            self.points[known[(co[:,2]<=0) | ~(error<=3.)]] = np.nan
        self.views.append((projection,center,xy))
        self.last_keyframe = time
        unknown = ~np.isfinite(self.points[:,0])
        if len(self.views)>=3 and unknown.any():
            projections, centers, frames = map(np.stack, zip(*self.views))
            self.points[unknown] = triangulate_local(self.camera,projections,centers,frames[:,unknown])

    def update(self, gray, time, map_pose=None):
        if time-self.last_frame > .16 or time-self.last_map > self.lifetime:
            self.pixels = self.pixels[:0]
            self.points = self.points[:0]
            self.views.clear()
            self.last_keyframe = -np.inf
        elif len(self.pixels):
            self._flow(gray)
        self.previous = gray
        self.last_frame = time
        if (map_pose is not None and map_pose['inliers']>=32 and map_pose['bins']>=5
                and map_pose['coverage']>=.035 and map_pose['median_px']<=2.0):
            self.last_map = time
            if time-self.last_keyframe >= .20:
                self._record_view(gray,map_pose,time)
        known = np.isfinite(self.points[:,0])
        return np.column_stack(((self.pixels[known]+.5)*2,self.points[known]))


def measure_local_pose(camera, observations, prior=None):
    if len(observations)<24:
        return None
    candidate, verified = pose(camera, observations)
    if (candidate is not None and len(verified)>=24 and consistent(prior,candidate,verified)
            and split_support(camera,candidate,verified)):
        return candidate
    return None


def replay(video, map_dir, pose_log, start, end):
    camera = resolve_query_camera(map_dir/'sparse/0',map_dir=map_dir)
    with pose_log.open(newline='') as stream:
        recorded = list(csv.DictReader(stream))
    probe = LocalLandmarks(camera)
    rows = []
    previous_fix = None
    cv2.setNumThreads(1)
    with av.open(str(video)) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_count = 2
        stream.codec_context.thread_type = 'AUTO'
        scaler = VideoReformatter()
        for index, frame in enumerate(clip.decode(stream)):
            if index == 0:
                zero = frame.pts
            source_time = float((frame.pts-zero)*stream.time_base)
            if source_time < start:
                continue
            if source_time > end:
                break
            row = recorded[index]
            if int(row['frame']) != index or abs(float(row['time'])-source_time) > .001:
                raise ValueError('Pose records and camera frames do not match')
            map_pose = None
            if row['valid'] == '1':
                if row['method'] != 'LK+map-PnP':
                    raise ValueError('Pose log must contain independently map-supported positions only')
                fields = ['inliers','bins','coverage','median_px',*(a+b for a in 'cfu' for b in 'xyz')]
                map_pose = {key:float(row[key]) for key in fields}
            gray = tracking_gray(frame,camera.width,camera.height,scaler)
            half = cv2.resize(gray,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
            observations = probe.update(half,source_time,map_pose)
            fallback = None
            if map_pose is None:
                prior = previous_fix[1] if previous_fix and source_time-previous_fix[0]<=.15 else None
                fallback = measure_local_pose(camera,observations,prior)
            measured = map_pose or fallback
            if measured:
                previous_fix = (source_time,measured)
            rows.append(dict(time=source_time, original_valid=map_pose is not None,
                             local_observations=len(observations), local_valid=fallback is not None,
                             position=[fallback['c'+v] for v in 'xyz'] if fallback else None))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('video','map','pose-log','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('start','end'):
        parser.add_argument('--'+name,type=float,required=True)
    args = parser.parse_args()
    result = replay(args.video,args.map,args.pose_log,args.start,args.end)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(f"Measured fallback frames: {sum(row['local_valid'] for row in result)}/{len(result)}")
