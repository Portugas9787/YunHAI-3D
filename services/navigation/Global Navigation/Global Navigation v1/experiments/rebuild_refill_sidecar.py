"""Build opt-in image patches for newly triangulated navigation landmarks."""

import argparse
import csv
import json
from pathlib import Path

import av
import cv2
import numpy as np

from rebuild_local_landmarks import (MAP, ORIGINAL, OUT, REPORTS, ROOT, SOURCES,
                                     calibration_rotation, digest, flatten_pose, original_poses,
                                     resize_for_map, resolve_query_camera)


def provenance(ref_names):
    states = {}
    for source, pose_file in SOURCES.items():
        data = json.loads((REPORTS / (pose_file + '_poses.json')).read_bytes())
        for record in data['frames']:
            if not record['valid']:
                continue
            name = f"{source}_{record['frame']:06}.jpg"
            if name in ref_names:
                cache = OUT / ('sift_' + source) / (name + '.npz')
                c, r = flatten_pose(record)
                states[name] = dict(source=source, frame=record['frame'], cache=cache,
                                    center=c, rotation=r, camera_id=1, photo=None)
    if not ref_names.difference(states):
        return states
    poses = original_poses()
    with (ORIGINAL / 'frames.csv').open(encoding='utf-8', newline='') as fn:
        for record in csv.DictReader(fn):
            source = Path(record['source']).stem
            name = f"{source}_{int(record['frame']):06}.jpg"
            if name in ref_names and name not in states:
                alias = record['name']
                c, r, camera_id = poses[alias]
                states[name] = dict(source=source, frame=int(record['frame']),
                                    cache=OUT / 'sift_original' / (alias + '.npz'),
                                    center=c, rotation=r, camera_id=camera_id,
                                    photo=ORIGINAL / 'images' / alias)
    assert not ref_names.difference(states)
    return states


def reference_images(states, camera):
    sources = {}
    for name, state in states.items():
        if state['photo'] is not None:
            yield name, cv2.imdecode(np.fromfile(state['photo'], np.uint8), cv2.IMREAD_GRAYSCALE)
        else:
            sources.setdefault(state['source'], {})[state['frame']] = name
    for source, names in sources.items():
        last = max(names)
        with av.open(str(ROOT / 'videos' / (source + '.mp4'))) as clip:
            stream = clip.streams.video[0]
            stream.codec_context.thread_count = 4
            for i, frame in enumerate(clip.decode(stream)):
                if i > last:
                    break
                if i in names:
                    gray = frame.reformat(format='gray').to_ndarray()
                    turn = calibration_rotation(frame, camera.width, camera.height)
                    yield names[i], resize_for_map(np.rot90(gray, turn), camera.width, camera.height)


def measured_uv(raw, expected, features):
    """Use the original recorded point, selecting among equal descriptor rows by pixel distance."""
    table = {}
    for i, desc in enumerate(features['desc']):
        table.setdefault(desc.tobytes(), []).append(i)
    result = np.empty((len(raw), 2), dtype=np.float64)
    for i, desc in enumerate(raw):
        candidates = table[desc.tobytes()]
        pixels = features['xy'][candidates]
        result[i] = pixels[np.argmin(np.linalg.norm(pixels - expected[i], axis=1))]
    return result


def select_patches(gray, xyz, desc, support, state, K, limit):
    full = (xyz - state['center']) @ state['rotation'].T
    projected = full[:, :2] / full[:, 2:3] * np.diag(K)[:2] + K[:2, 2]
    with np.load(state['cache'], allow_pickle=False) as features:
        uv = measured_uv(desc, projected, features)
    error = np.linalg.norm(uv - projected, axis=1)
    uv = uv * .5 - .5
    height, width = gray.shape
    corner = cv2.cornerMinEigenVal(gray, blockSize=3)
    good = []
    for index, (x, y) in enumerate(np.rint(uv).astype(int)):
        if 9 <= x < width - 9 and 9 <= y < height - 9 and error[index] <= 3.:
            strength = float(corner[y-1:y+2, x-1:x+2].max())
            if strength > 3e-5:
                score = np.sqrt(strength) * np.log1p(min(int(support[index]), 24)) / (1 + .5 * error[index])
                good.append((score, index, x, y))
    cells = {}
    occupied = set()
    hits = []
    for _, i, x, y in sorted(good, reverse=True):
        cell, tiny = (x * 10 // width, y * 7 // height), (x // 4, y // 4)
        if tiny in occupied or cells.get(cell, 0) >= 5:
            continue
        hits.append(i)
        occupied.add(tiny)
        cells[cell] = cells.get(cell, 0) + 1
        if len(hits) >= limit:
            break
    hits = np.asarray(hits, dtype=int)
    return uv[hits], xyz[hits], full[hits, 2]


def build(bank, target):
    cv2.setNumThreads(1)
    associated = json.loads(bank.with_suffix('.json').read_bytes())
    camera = resolve_query_camera(MAP / 'sparse/0', map_dir=MAP)
    K = camera.calibration_matrix()
    frozen = digest(MAP / 'frozen.json')
    with np.load(bank, allow_pickle=False) as arrays:
        assert arrays['frozen_sha256'].item() == associated['frozen_sha256'] == frozen
        ref_names = arrays['ref_names'].tolist()
        ref, identifiers = arrays['ref_ids'], arrays['landmark_ids']
        xyz, desc = arrays['xyz'], arrays['desc']
    record_by_name = provenance(set(ref_names))
    indices = {name: np.flatnonzero(ref == i) for i, name in enumerate(ref_names)}
    _, repeated, how_many = np.unique(identifiers, return_inverse=True, return_counts=True)
    support = how_many[repeated]
    width, height, limit = camera.width // 2, camera.height // 2, 250
    records = []
    for name, image in reference_images(record_by_name, camera):
        i = indices[name]
        state = record_by_name[name]
        small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        uv, world, depth = select_patches(small, xyz[i], desc[i], support[i], state, K, limit)
        if len(uv) >= 25:
            fixed_uv = np.zeros((limit, 2), np.float32)
            fixed_xyz = np.zeros((limit, 3), np.float32)
            fixed_uv[:len(uv)] = uv
            fixed_xyz[:len(uv)] = world
            records.append((name, small, fixed_uv, fixed_xyz, len(uv), state['center'],
                            state['rotation'][2], -state['rotation'][1], np.median(depth),
                            state['camera_id']))
    if not records:
        raise RuntimeError('No measured reference patches in the new landmark bank')
    names, images, uv, xyz, counts, centers, forwards, ups, depths, camera_ids = zip(*records)
    np.savez(target, **{key: np.stack(val) for key, val in (
        ('images', images), ('uv', uv), ('xyz', xyz), ('counts', counts),
        ('centers', centers), ('forwards', forwards), ('ups', ups),
        ('depths', depths), ('camera_ids', camera_ids))},
        K=K, reference_K=np.repeat(K[None, :, :], len(names), axis=0))
    summary = dict(frozen_sha256=frozen, bank_sha256=digest(bank), ref_names=list(names),
                   total_reference_frames=len(names), total_observations=int(sum(counts)),
                   active_points_per_frame_median=float(np.median(counts)))
    target.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'ref_names'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bank', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    build(args.bank, args.target)
