"""Compare measured eastern-aisle trajectories and inspect actual multiview bridges.

The region/recordings are identified on the baseline before candidate inspection.
Distances are arbitrary monocular units, never physical aisle width or pose truth.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct

import numpy as np
import pycolmap as pc
from PIL import Image, ImageDraw
from build_channel_map_20261208 import ROOT, WORK, RAW, BASE, load, save_json, read_records, digest


def read_runtime_centers(path):
    output = {}
    with Path(path).open('rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        for _ in range(n):
            ident, qw, qx, qy, qz, tx, ty, tz, cam = struct.unpack('<i7di', f.read(64))
            name = bytearray()
            while (byte := f.read(1)) != b'\0':
                if not byte:
                    raise ValueError('Truncated runtime image name')
                name.extend(byte)
            count, = struct.unpack('<Q', f.read(8))
            f.seek(count * 24, 1)
            rotation = pc.Rotation3d(np.array([qx, qy, qz, qw])).matrix()
            output[name.decode('utf8')] = -rotation.T @ np.array([tx, ty, tz])
    return output


def similarity(a, b):
    ac, bc = a.mean(0), b.mean(0)
    x, y = a-ac, b-bc
    u, sv, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.eye(3)
    sign[2,2] = np.linalg.det(u @ vt)
    rot = u @ sign @ vt
    scale = np.sum(sv * np.diag(sign)) / np.mean(np.sum(x*x, axis=1))
    trans = bc - scale * rot @ ac
    return scale, rot, trans


def east_sections(paths):
    samples = []
    for y in np.linspace(7., 9., 9):
        crossings = {}
        for source in ('route_sample1.mp4', 'route_sample2.mp4', 'route_sample3.mp4', 'route_sample5.mp4', 'route_sample6.mp4'):
            values = []
            sequence = paths.get(source, [])
            for (ta, a), (tb, b) in zip(sequence, sequence[1:]):
                if tb-ta > .85 or abs(b[1]-a[1]) < 1e-9 or not min(a[1], b[1]) <= y < max(a[1], b[1]):
                    continue
                x = a[0] + (y-a[1])*(b[0]-a[0])/(b[1]-a[1])
                if x > 4.0:
                    values.append(float(x))
            crossings[source] = values
        # Sources 2/3 follow the outer baseline branch; 1/5 its inner branch.
        inner = [x for s in ('route_sample1.mp4','route_sample5.mp4') for x in crossings[s]]
        outer = [x for s in ('route_sample2.mp4','route_sample3.mp4') for x in crossings[s]]
        samples.append(dict(y=float(y), source_crossings_x=crossings,
                            outer_minus_inner_x=float(np.median(outer)-np.median(inner)) if inner and outer else None))
    values = [r['outer_minus_inner_x'] for r in samples if r['outer_minus_inner_x'] is not None]
    return dict(section_y=[7.,9.], x_min=4., sections=samples,
                median_separation_x=float(np.median(values)) if values else None,
                interpretation='Measured recorded centerline horizontal separation, not corridor width or surveyed accuracy')


def run(candidate, output):
    rows = read_records(RAW / 'frames.csv')
    rec = pc.Reconstruction(candidate / 'sparse/0')
    old = read_runtime_centers(BASE / 'sparse/0/images.bin')
    new = {im.name: im.projection_center() for im in rec.images.values() if im.has_pose}
    common = sorted(set(old) & set(new))
    completed=load(candidate/'completed.json')
    anchored=completed.get('phase')=='anchored_route_bundle_adjusted'
    if anchored:
        scale,rotation,translation=1.,np.eye(3),np.zeros(3)
    else:
        scale, rotation, translation = similarity(np.array([new[n] for n in common]), np.array([old[n] for n in common]))
    aligned = {name: scale * rotation @ point + translation for name, point in new.items()}
    layout = load(BASE / 'coordinates.json')
    basis, origin = np.array(layout['basis']), np.array(layout['origin'])
    project = lambda p: basis @ (p-origin)
    paths = [{}, {}]
    for index, centers in enumerate((old, aligned)):
        for row in rows:
            if row['name'] in centers:
                paths[index].setdefault(row['source'], []).append((row['time'], project(centers[row['name']])))
    by_name = {r['name']: r for r in rows}
    source_by_id = {im.image_id: by_name[im.name]['source'] for im in rec.images.values()}
    old_east = {im.image_id for im in rec.images.values() if im.has_pose and im.name in aligned
                and source_by_id[im.image_id] in ('route_sample1.mp4','route_sample2.mp4','route_sample3.mp4','route_sample5.mp4')
                and project(aligned[im.name])[0] > 4.0 and 7. <= project(aligned[im.name])[1] <= 9.}
    queries, count_by_source, bridged_points = [], Counter(), set()
    for row in rows:
        if row['source'] != 'route_sample6.mp4' or row['name'] not in new:
            continue
        im = rec.find_image_with_name(row['name'])
        xy = project(aligned[im.name])
        counts, both = Counter(), 0
        for p in im.points2D:
            if not p.has_point3D():
                continue
            point = rec.point3D(p.point3D_id)
            sources = {source_by_id[e.image_id] for e in point.track.elements if e.image_id in old_east}
            counts.update(sources)
            if sources & {'route_sample1.mp4','route_sample5.mp4'} and sources & {'route_sample2.mp4','route_sample3.mp4'}:
                both += 1
                bridged_points.add(int(p.point3D_id))
        if counts:
            count_by_source.update(counts)
            queries.append(dict(name=im.name,time_s=row['time'],xy=xy.tolist(),east_reference_landmark_counts=dict(counts),
                                points_shared_with_both_baseline_branches=both))
    before, after = map(east_sections, paths)
    report = dict(candidate=str(candidate), candidate_completion_sha256=digest(candidate/'completed.json'),
        baseline_runtime=str(BASE), baseline_frozen_sha256=digest(BASE/'frozen.json'),
        alignment=dict(kind='Exact unchanged old-anchor coordinate frame; no fitted transform' if anchored else 'least-squares Sim3 over all common old cameras for display/comparison only',
                       scale=float(scale), rotation=rotation.tolist(), translation=translation.tolist(), common_cameras=len(common)),
        old_camera_aligned_displacement_p50_p95_max=np.percentile([np.linalg.norm(aligned[n]-old[n]) for n in common],[50,95,100]).tolist(),
        baseline_east_sections=before, candidate_east_sections=after,
        sample6_east_reference_observation_counts=dict(count_by_source),
        sample6_distinct_landmarks_linking_both_baseline_branches=len(bridged_points), sample6_queries=queries,
        limitation='No surveyed position or passage-width truth. Same-y sections compare recorded centerlines, including possible legitimate lateral camera motion. Sim3 affects this diagnostic only; model/poses are untouched.')
    output.mkdir(parents=True, exist_ok=True)
    save_json(output/'aisle_comparison.json',report)
    palette = ['#d64b45','#327eb4','#dfae00','#49a357','#ae65b2','#02a8aa']
    picture = Image.new('RGB',(1800,1000),'white')
    draw = ImageDraw.Draw(picture)
    for side, source_paths in enumerate(paths):
        px = lambda xy: (float(xy[0])*48+370+side*900, 870-float(xy[1])*48)
        draw.text((30+side*900,25), 'Baseline recorded paths' if not side else ('Sample6 + route BA (exact old-anchor frame)' if anchored else 'Sample6 + geometric refinement (Sim3 aligned)'),fill='#263238')
        for i, source in enumerate([f'route_sample{j}.mp4' for j in range(1,7)]):
            sequence = source_paths.get(source, [])
            for (ta,a),(tb,b) in zip(sequence,sequence[1:]):
                if tb-ta <= .85:
                    draw.line([px(a),px(b)],fill=palette[i],width=3 if i==5 else 2)
            draw.text((35+side*900,60+i*22),source,fill=palette[i])
        draw.rectangle([px([4.,9.]),px([7.2,7.])],outline='#222222',width=2)
        val=(before if not side else after)['median_separation_x']
        draw.text((30+side*900,950),f'East-section median horizontal separation: {val:.5f} map units' if val is not None else 'East section unavailable',fill='#263238')
    picture.save(output/'aisle_before_after.png')
    print(json.dumps({k:report[k] for k in ('sample6_east_reference_observation_counts','sample6_distinct_landmarks_linking_both_baseline_branches')},indent=2))
    print(json.dumps(dict(baseline_separation=before['median_separation_x'],candidate_separation=after['median_separation_x'])))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=WORK/'candidates/joint')
    parser.add_argument('--output',type=Path,default=ROOT/'results/channel_navigation_20261208/geometry')
    args=parser.parse_args()
    run(args.candidate,args.output)
