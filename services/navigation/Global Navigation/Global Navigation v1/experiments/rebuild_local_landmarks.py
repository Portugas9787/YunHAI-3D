"""Triangulate new RGB feature tracks in the frozen navigation coordinate system."""

from collections import Counter
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import av
import cv2
import numpy as np
import pycolmap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from tracker.navigation_assets import resolve_query_camera
from tracker.online import calibration_rotation, resize_for_map

REPORTS = ROOT / 'results/route_sample8_video11_map_20261210'
MAP = ROOT / 'map/channel_navigation_sample8_video11_20261210'
OUT = ROOT / '.cache/rebuild_landmarks'
SOURCES = {'route_sample8': 'route_sample8_reviewed', 'video11': 'video11'}
ORIGINAL = ROOT / '.cache/channel_navigation_20261208/reconstruction'


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def flatten_pose(record):
    c = np.asarray(record['center'])
    z = np.asarray(record['forward'])
    y = -np.asarray(record['up'])
    return c, np.vstack((np.cross(y, z), y, z))


def keyframes(poses, source, focused):
    available = {
        v['frame']: v for v in poses if v['valid'] and v['inliers'] >= 24
        and v['median_px'] <= 1.8
        and not (source == 'video11' and 22.7 <= v['time'] <= 29.2)
        and (not focused or source != 'route_sample8' or 30.5 <= v['time'] <= 52.)
    }
    rows = list(available.values())
    for i, v in enumerate(rows):
        others = rows[max(0, i - 2):i] + rows[i + 1:i + 3]
        if any(
            0 < abs(u['time'] - v['time']) <= .95
            and np.linalg.norm(np.subtract(u['center'], v['center'])) <= .07 + .90 * abs(u['time'] - v['time'])
            for u in others
        ):
            yield v


def feature_extractor():
    opts = pycolmap.FeatureExtractionOptions()
    opts.num_threads = 1
    opts.sift.first_octave = -1
    opts.sift.max_num_features = 3500
    return pycolmap.Sift(opts, pycolmap.Device.cpu)


def features(sift, image):
    kp, desc = sift.extract(np.ascontiguousarray(image))
    _, unrepeat = np.unique(np.rint(kp[:, :2] * 2).astype(np.int32),
                            axis=0, return_index=True)
    keep = np.sort(unrepeat)
    # Use identical RootSIFT quantization to the supplemental index.
    return kp[keep, :2], np.rint(desc[keep] * 512).clip(0, 255).astype(np.uint8)


def extract(camera, source, focused):
    evidence = REPORTS / (SOURCES[source] + '_poses.json')
    data = json.loads(evidence.read_bytes())
    video = ROOT / 'videos' / (source + '.mp4')
    assert digest(video) == data['source_sha256'], 'Training video differs from its pose report'
    assert digest(MAP / 'frozen.json') == data['frozen_sha256'], 'Pose report uses a different map'
    chosen = {r['frame']: r for r in keyframes(data['frames'], source, focused)}
    cache = OUT / ('sift_' + source)
    cache.mkdir(exist_ok=True)
    sift = feature_extractor()
    rows = []
    with av.open(str(video)) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_count = 4
        for i, frame in enumerate(clip.decode(stream)):
            if i not in chosen:
                if i > max(chosen):
                    break
                continue
            name = f'{source}_{i:06}.jpg'
            path = cache / (name + '.npz')
            if not path.is_file():
                image = frame.reformat(format='gray').to_ndarray()
                turn = calibration_rotation(frame, camera.width, camera.height)
                image = resize_for_map(np.rot90(image, turn), camera.width, camera.height)
                xy, desc = features(sift, image)
                np.savez(path, xy=xy, desc=desc)
            with np.load(path) as saved:
                state = dict(chosen[i], name=name, source=source, pixels=saved['xy'], desc=saved['desc'])
            state['center'], state['rotation'] = flatten_pose(state)
            state['float_desc'] = np.ascontiguousarray(state['desc'], np.float32)
            rows.append(state)
    assert len(rows) == len(chosen)
    print(f'{source}: {len(rows)} approved keyframes', flush=True)
    return rows, data['source_sha256']


def original_poses():
    """Read the published camera poses; do not recompute or move map anchors."""
    poses = {}
    with (MAP / 'sparse/0/images.bin').open('rb') as stream:
        count, = struct.unpack('<Q', stream.read(8))
        for _ in range(count):
            _, qw, qx, qy, qz, tx, ty, tz, camera_id = struct.unpack('<i7di', stream.read(64))
            name = bytearray()
            while (byte := stream.read(1)) != b'\0':
                if not byte:
                    raise ValueError('Truncated published COLMAP pose name')
                name.extend(byte)
            n, = struct.unpack('<Q', stream.read(8))
            stream.seek(n * 24, 1)
            r = pycolmap.Rotation3d(np.array([qx, qy, qz, qw])).matrix()
            poses[name.decode('utf-8')] = (-r.T @ np.array([tx, ty, tz]), r, camera_id)
    return poses


def nearby_original_views(camera, frames):
    """Use real training camera geometry to recover wider-baseline shared features."""
    frozen = json.loads((MAP / 'frozen.json').read_bytes())
    training = {item['file']: item['sha256'] for item in frozen['training_sources']}
    assert training.keys().isdisjoint(f'video{i}.mp4' for i in range(7, 11))
    poses = original_poses()
    with (ORIGINAL / 'frames.csv').open(encoding='utf-8', newline='') as fn:
        samples = [r for r in csv.DictReader(fn) if r['name'] in poses and r['source'] in training]
    centers = np.stack([poses[r['name']][0] for r in samples])
    forwards = np.stack([poses[r['name']][1][2] for r in samples])
    names = np.asarray([r['source'] for r in samples])
    times = np.asarray([float(r['time']) for r in samples])
    chosen = set()
    seeds = [r for r in frames if r['source'] == 'route_sample8' and 30.5 <= r['time'] <= 52.]
    for seed in seeds[::3]:
        ds = np.linalg.norm(centers - seed['center'], axis=1)
        cos = forwards @ seed['rotation'][2]
        for aim, radius in [(0.18, .40), (.57, .35), (.93, .42), (1.32, .42)]:
            good = np.flatnonzero((np.abs(ds - aim) < radius) & (cos > .77))
            score = np.abs(ds[good] - aim) + 2.2 * (1 - cos[good])
            for j in good[np.argsort(score)[:15]]:
                if any(names[i] == names[j] and abs(times[i] - times[j]) < .7 for i in chosen):
                    continue
                chosen.add(j)
                break
    old = []
    metadata = {}
    cache = OUT / 'sift_original'
    cache.mkdir(exist_ok=True)
    sift = feature_extractor()
    for j in sorted(chosen):
        record = samples[j]
        stem = Path(record['source']).stem
        frame = int(record['frame'])
        name = f'{stem}_{frame:06}.jpg'
        jpg = ORIGINAL / 'images' / record['name']
        path = cache / (record['name'] + '.npz')
        if not path.is_file():
            # Cached images are the actual calibrated frames used in the old reconstruction.
            pixels = cv2.imdecode(np.fromfile(jpg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if pixels.shape != (camera.height, camera.width):
                raise ValueError(f'Unexpected source calibration for {record["name"]}')
            xy, desc = features(sift, pixels)
            np.savez(path, xy=xy, desc=desc)
        with np.load(path) as saved:
            xy, desc = saved['xy'], saved['desc']
        center, rotation, camera_id = poses[record['name']]
        old.append(dict(frame=frame, time=float(record['time']), name=name, source=stem,
                        center=center, rotation=rotation, camera_id=camera_id, inliers=100,
                        pixels=xy, desc=desc, float_desc=np.ascontiguousarray(desc, np.float32)))
        item = metadata.setdefault(stem, dict(sha256=training[record['source']],
                                              retained_pose_views=0))
        item['retained_pose_views'] += 1
    print(f'Existing calibrated training frames: {len(old)} across {len(metadata)} sources', flush=True)
    return old, metadata


def select_pairs(frames):
    """Retain neighboring images and independent views from a second pass."""
    centers = np.asarray([f['center'] for f in frames])
    fronts = np.asarray([f['rotation'][2] for f in frames])
    times = np.asarray([f['time'] for f in frames])
    sources = np.asarray([f['source'] for f in frames])
    pairs = set()
    for i, frame in enumerate(frames):
        dt = np.abs(times - times[i])
        ds = np.linalg.norm(centers - centers[i], axis=1)
        cos = fronts @ fronts[i]
        same = sources == frame['source']
        near = (np.arange(len(frames)) > i) & same & (dt <= 1.65) & (cos >= .64) & (ds <= 1.1)
        linked = np.flatnonzero(near)
        for j in linked[:4]:
            pairs.add((i, int(j)))
        other = (~same | (dt >= 3.)) & (cos >= .79) & (ds <= 1.30) & (ds >= .045)
        ranked = np.argsort(ds + .65 * (1 - cos) + .14 * (ds < .13))
        chosen = []
        for j in ranked[other[ranked]]:
            if any(sources[k] == sources[j] and abs(times[k] - times[j]) < .9 for k in chosen):
                continue
            pairs.add(tuple(sorted((i, int(j)))))
            chosen.append(j)
            if len(chosen) >= 3:
                break
    return sorted(pairs)


def skew(v):
    x, y, z = v
    return np.asarray(((0, -z, y), (z, 0, -x), (-y, x, 0)))


def pair_matches(a, b, index_a, index_b, ik):
    ids, distance = index_b.knnSearch(a['float_desc'], 2, params={'checks': 42})
    q = np.flatnonzero(distance[:, 0] < .81 ** 2 * distance[:, 1])
    j = ids[q, 0]
    if len(q) == 0:
        return np.empty((0, 3))
    reverse, d2 = index_a.knnSearch(b['float_desc'][j], 2, params={'checks': 36})
    keep = (reverse[:, 0] == q) & (d2[:, 0] < .86 ** 2 * d2[:, 1])
    q, j = q[keep], j[keep]
    relative = b['rotation'] @ a['rotation'].T
    translate = b['rotation'] @ (a['center'] - b['center'])
    if np.linalg.norm(translate) >= .007:
        F = ik.T @ skew(translate) @ relative @ ik
        u = np.column_stack((a['pixels'][q], np.ones(len(q))))
        v = np.column_stack((b['pixels'][j], np.ones(len(j))))
        ep0 = v @ F
        ep1 = u @ F.T
        denom = np.linalg.norm(ep0[:, :2], axis=1) ** 2 + np.linalg.norm(ep1[:, :2], axis=1) ** 2
        error = np.abs(np.einsum('ij,ij->i', v, ep1)) / np.sqrt(np.maximum(denom, 1e-18))
        keep = error <= (3. if min(a['inliers'], b['inliers']) < 65 else 2.3)
        q, j = q[keep], j[keep]
    return np.column_stack((q, j, distance[q, 0] / np.maximum(distance[q, 1], 1e-10)))


def tracks(frames, K):
    indexes = [cv2.flann_Index(f['float_desc'], dict(algorithm=1, trees=3)) for f in frames]
    pairs = select_pairs(frames)
    ik = np.linalg.inv(K)
    edges = []
    for n, (i, j) in enumerate(pairs):
        hits = pair_matches(frames[i], frames[j], indexes[i], indexes[j], ik)
        edges.extend((float(score), (i, int(q)), (j, int(t))) for q, t, score in hits)
        if not (n + 1) % 45 or n + 1 == len(pairs):
            print(f'Matched image pairs {n+1}/{len(pairs)}, {len(edges):,} verified observations', flush=True)
    parents = {}
    known = {}

    def root(item):
        if item not in parents:
            parents[item] = item
            known[item] = {item[0]: item[1]}
        while parents[item] != item:
            parents[item] = parents[parents[item]]
            item = parents[item]
        return item

    for _, a, b in sorted(edges):
        i, j = root(a), root(b)
        if i == j or not known[i].keys().isdisjoint(known[j]):
            continue
        if len(known[i]) < len(known[j]):
            i, j = j, i
        parents[j] = i
        known[i].update(known.pop(j))
    return list(known.values()), len(pairs), len(edges)


def triangulate(frames, observations, K, cutoff):
    # All rays use the retained camera poses in the frozen coordinate system.
    i, j = np.asarray(list(observations.items())).T
    C = np.stack([frames[k]['center'] for k in i])
    R = np.stack([frames[k]['rotation'] for k in i])
    pixels = np.stack([frames[k]['pixels'][q] for k, q in zip(i, j)])
    directions = (pixels - K[:2, 2]) / np.diag(K)[:2]
    rays = np.einsum('nij,ni->nj', R, np.column_stack((directions, np.ones(len(i)))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    angle_cos = (rays @ rays.T).min()
    if angle_cos > cutoff:
        return 'parallax', None
    row = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    try:
        X = np.linalg.solve(row.sum(0), np.einsum('nij,nj->i', row, C))
    except np.linalg.LinAlgError:
        return 'degenerate', None
    camera = np.einsum('nij,nj->ni', R, X - C)
    depth = camera[:, 2]
    if np.min(depth) <= .10 or np.max(depth) >= 28.:
        return 'depth', None
    reproj = camera[:, :2] / depth[:, None] * np.diag(K)[:2] + K[:2, 2]
    error = np.linalg.norm(reproj - pixels, axis=1)
    if np.median(error) > 1.6 or np.percentile(error, 90) > 2.65 or error.max() > 4.2:
        return 'reprojection', None
    angle = math.degrees(math.acos(np.clip(angle_cos, -1., 1.)))
    return 'accepted', (X, float(np.median(depth)), float(np.median(error)), angle)


def summary(a):
    return np.percentile(a, (10, 50, 90, 100)).tolist() if len(a) else []


def build(focused, with_original):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(81)
    OUT.mkdir(exist_ok=True)
    camera = resolve_query_camera(MAP / 'sparse/0', map_dir=MAP)
    K = camera.calibration_matrix()
    frames, sources = [], {}
    for source in SOURCES:
        if focused and source != 'route_sample8':
            continue
        items, dig = extract(camera, source, focused)
        sources[source] = dict(sha256=dig, retained_pose_views=len(items))
        frames.extend(items)
    if with_original:
        raw_frames, metadata = nearby_original_views(camera, frames)
        frames.extend(raw_frames)
        sources.update(metadata)
    found, pairs, edges = tracks(frames, K)
    lengths = Counter(map(len, found))
    statuses = Counter()
    accepted = []
    for item in found:
        if len(item) < 3:
            continue
        code, result = triangulate(frames, item, K, math.cos(math.radians(1.35)))
        statuses[code] += 1
        if result is not None:
            X, depth, error, angle = result
            accepted.append((item, X, depth, error, angle))
    if not accepted:
        raise RuntimeError('No sufficiently supported triangulations')
    # An already mapped corner does not count as new geometry.
    frozen_xyz = np.ascontiguousarray(np.load(MAP / 'sift/world.npy', mmap_mode='r'), dtype=np.float32)
    frozen = cv2.flann_Index(frozen_xyz, dict(algorithm=1, trees=2))
    candidate_xyz = np.ascontiguousarray(np.stack([s[1] for s in accepted]), dtype=np.float32)
    _, squared_distance = frozen.knnSearch(candidate_xyz, 1, params={'checks': 128})
    distance = np.sqrt(squared_distance[:, 0])
    accepted = [row for row, d in zip(accepted, distance) if d > max(.012, .003 * row[2])]
    unique_space = set()
    xyz, desc, ref, ids = [], [], [], []
    angles, errors, counts = [], [], []
    cross_recording_points = 0
    source_points, source_descriptors = Counter(), Counter()
    source_to_views = {src: set() for src in sources}
    for item, X, depth, error, angle in sorted(accepted, key=lambda x: (-len(x[0]), x[3])):
        grid = tuple(np.rint(X / .01).astype(int))
        if grid in unique_space:
            continue
        unique_space.add(grid)
        index = len(unique_space) - 1
        angles.append(angle)
        errors.append(error)
        counts.append(len(item))
        participating = {frames[k]['source'] for k in item}
        source_points.update(participating)
        cross_recording_points += len(participating) > 1
        for k, key in item.items():
            xyz.append(X)
            desc.append(frames[k]['desc'][key])
            ref.append(k)
            ids.append(index)
            source = frames[k]['source']
            source_descriptors[source] += 1
            source_to_views[source].add(k)
    used, ref_ids = np.unique(np.asarray(ref, dtype=np.int32), return_inverse=True)
    name = 'triangulated_focus' if focused else 'triangulated'
    if with_original and focused:
        name += '_cross_recording'
    bank = OUT / (name + '.npz')
    np.savez_compressed(bank, frozen_sha256=np.array(digest(MAP / 'frozen.json')),
                        ref_names=np.array([frames[i]['name'] for i in used]),
                        camera_ids=np.array([frames[i].get('camera_id', 0) for i in used], dtype=np.int32),
                        ref_ids=ref_ids.astype(np.int32),
                        landmark_ids=np.array(ids, dtype=np.int64), xyz=np.asarray(xyz, dtype=np.float32),
                        desc=np.asarray(desc, dtype=np.uint8).reshape(-1, 128))
    for src, measurements in sources.items():
        selected = [frames[i] for i in sorted(source_to_views[src])]
        centers = np.asarray([f['center'] for f in selected])
        forwards = np.asarray([f['rotation'][2] for f in selected])
        direction_span = (math.degrees(math.acos(np.clip((forwards @ forwards.T).min(), -1., 1.)))
                          if len(selected) else 0.)
        measurements.update(new_points=source_points[src], descriptor_count=source_descriptors[src],
                            contributing_views=len(selected), direction_span_deg=direction_span,
                            camera_center_xyz_min_max=[centers.min(0).tolist(), centers.max(0).tolist()]
                            if len(selected) else [],
                            time_range_s=[min(f['time'] for f in selected), max(f['time'] for f in selected)]
                            if len(selected) else [])
    report = dict(frozen_sha256=digest(MAP / 'frozen.json'), sources=sources, examined_pairs=pairs,
                  verified_pair_matches=edges, track_lengths=dict(sorted(lengths.items())),
                  triangulation=dict(statuses), filtered_as_already_mapped=statuses['accepted'] - len(accepted),
                  landmark_count=len(unique_space), reference_count=len(used), descriptor_count=len(ref),
                  cross_recording_points=cross_recording_points,
                  parallax_deg_p10_p50_p90_p100=summary(angles), reproj_px_p10_p50_p90_p100=summary(errors),
                  observations_p10_p50_p90_p100=summary(counts))
    (OUT / (name + '.json')).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--focus', action='store_true')
    parser.add_argument('--original-refs', action='store_true')
    args = parser.parse_args()
    build(args.focus, args.original_refs)
