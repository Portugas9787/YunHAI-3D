"""Read-only cross-recording PnP evidence for every sample in a time window.

This is an internal constraint probe of a closed training model, not held-out
accuracy or a map repair. References never come from the query recording;
query-owned point IDs are excluded. No full Reconstruction is loaded.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import struct
import time

import cv2
import numpy as np
import pycolmap as pc

from probe_single_frame_pnp_20261203 import (
    PAIR_BASE, read_selected_images, read_selected_points, read_matches, coverage, evaluation,
)
from position_all_videos_20261203 import digest, read_rows


def choose_references(query, candidates, meta, registered, *, maximum=10, separation=.4):
    """Round-robin recordings after sorting by pair support; never use poses."""
    pools = defaultdict(list)
    seen = set()
    for count, name, config in sorted(candidates, key=lambda x: (-x[0], x[1])):
        if (name in seen or name not in registered or name not in meta
                or meta[name]['source'] == meta[query]['source']):
            continue
        seen.add(name)
        source = meta[name]['source']
        if any(abs(float(meta[name]['time'])-float(meta[other]['time'])) < separation
               for _, other in pools[source]):
            continue
        pools[source].append((count, name))
    order = sorted(pools, key=lambda s: (-pools[s][0][0], s))
    queues = {s: deque(pools[s]) for s in order}
    selected = []
    while len(selected) < maximum and any(queues.values()):
        for source in order:
            if queues[source] and len(selected) < maximum:
                selected.append(queues[source].popleft()[1])
    return selected


def cross_correspondences(query, references, pairings, images, points, meta,
                          *, minimum_votes=2, maximum_point_error=2.):
    if minimum_votes < 2:
        raise ValueError('At least two distinct reference images must agree')
    own = set(map(int, images[query]['data']['point']))-{-1} if query in images else set()
    votes = defaultdict(lambda: defaultdict(set))
    excluded = []
    for name in dict.fromkeys(references):
        if meta[name]['source'] == meta[query]['source']:
            excluded.append(name)
            continue
        for qi, ri in pairings[name][0]:
            if int(ri) >= len(images[name]['data']):
                raise ValueError('Matched reference keypoint index is outside its model record')
            pid = int(images[name]['data']['point'][ri])
            point = points.get(pid)
            if (pid < 0 or point is None or point['track_size'] < 3
                    or not 0 <= point['error'] <= maximum_point_error
                    or not np.isfinite(point['xyz']).all()):
                continue
            votes[int(qi)][pid].add(name)
    chosen, conflicting, insufficient, existing = [], 0, 0, 0
    for qi, alternatives in votes.items():
        # Reject even a 2-vs-1 majority; do not resolve ambiguity by continuity.
        if len(alternatives) != 1:
            conflicting += 1
            continue
        pid, refs = next(iter(alternatives.items()))
        if pid in own:
            existing += 1
            continue
        if len(refs) < minimum_votes:
            insufficient += 1
            continue
        chosen.append(dict(query_index=qi, point3D_id=pid, support_count=len(refs), references=sorted(refs)))
    unique, used = [], set()
    for row in sorted(chosen, key=lambda r: (-r['support_count'], r['query_index'])):
        if row['point3D_id'] not in used:
            unique.append(row)
            used.add(row['point3D_id'])
    return unique, dict(query_features_with_eligible_votes=len(votes), accepted=len(unique),
        same_source_references_excluded=sorted(excluded), conflicting_query_features_rejected=conflicting,
        existing_query_point_ids_excluded=len(own), existing_query_point_features_rejected=existing,
        insufficient_vote_features=insufficient, duplicate_point_ids_removed=len(chosen)-len(unique),
        minimum_reference_votes=minimum_votes)


def read_cameras(path):
    """Read only camera records; model type determines the parameter count."""
    cameras = {}
    with Path(path).open('rb') as stream:
        count, = struct.unpack('<Q', stream.read(8))
        if not 0 < count <= 10000:
            raise ValueError('Unexpected camera count')
        for _ in range(count):
            ident, model, width, height = struct.unpack('<IiQQ', stream.read(24))
            cam = pc.Camera.create_from_model_id(ident, pc.CameraModelId(model), 1., width, height)
            cam.params = np.frombuffer(stream.read(8*len(cam.params)), '<f8').copy()
            if ident in cameras or not np.isfinite(cam.params).all() or not cam.verify_params():
                raise ValueError('Invalid or duplicate camera parameters')
            cameras[ident] = cam
        if stream.read(1):
            raise ValueError('Unexpected trailing camera bytes')
    return cameras


def read_image_index(path):
    """Scan small headers, seeking past all observations without retaining them."""
    index = {}
    with Path(path).open('rb') as stream:
        count, = struct.unpack('<Q', stream.read(8))
        for _ in range(count):
            header = struct.unpack('<idddddddi', stream.read(64))
            name = bytearray()
            while (char := stream.read(1)) != b'\0':
                if not char or len(name) > 1000:
                    raise ValueError('Invalid image name')
                name.extend(char)
            name = name.decode()
            size, = struct.unpack('<Q', stream.read(8))
            if size > 100000 or name in index:
                raise ValueError('Invalid image record')
            index[name] = dict(image_id=header[0], camera_id=header[-1], keypoints=size)
            stream.seek(24*size, 1)
        if stream.tell() != Path(path).stat().st_size:
            raise ValueError('Image record length mismatch')
    return index


def snapshot(paths):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths}


def validate_inputs(candidate, stage):
    """Bind a completed checkpoint to its raw training matching, without a Rec."""
    names = ('refinement.json', 'positioning.json', 'retriangulation.json',
             'reregistration.json', 'group_intrinsics.json')
    markers = [candidate/name for name in names if (candidate/name).is_file()]
    if len(markers) != 1:
        raise ValueError('Require exactly one completed checkpoint marker')
    marker = markers[0]
    report = json.loads(marker.read_text(encoding='utf-8'))
    allowed = ('positioning_complete', 'fixed_rotation_complete', 'joint_complete',
               'retriangulation_complete', 'reregistration_complete',
               'group_focal_only_complete', 'group_joint_complete')
    if report.get('phase') not in allowed or report.get('numerically_valid') is not True:
        raise ValueError('Checkpoint is incomplete or numerically invalid')
    inputs = json.loads((stage/'inputs.json').read_text(encoding='utf-8'))
    complete = json.loads((stage/'matching.complete').read_text(encoding='utf-8'))
    if not report.get('manifest_hash') or any(x.get('manifest_hash') != report['manifest_hash'] for x in (inputs, complete)):
        raise ValueError('Checkpoint and raw matching belong to different manifests')
    records = read_rows(candidate/'frames.csv')
    if records != read_rows(stage/'frames.csv') or len({r['name'] for r in records}) != len(records):
        raise ValueError('Raw and checkpoint sample rows differ or are duplicated')
    counts = dict(Counter(r['source'] for r in records))
    declared = {r['file']: r['sampled'] for r in report['training_sources']}
    held = report.get('held_out_sources', [])
    if counts != declared or set(counts) & set(held) or held != inputs.get('held_out_sources', []):
        raise ValueError('Training source counts or excluded query sources differ')
    paths = [marker, candidate/'frames.csv', candidate/'sources.csv', stage/'frames.csv',
             stage/'sources.csv', stage/'inputs.json', stage/'matching.complete', stage/'database.db']
    hashes = {str(p): digest(p) for p in paths}
    for name, key in (('frames.csv', 'frames_sha256'), ('sources.csv', 'sources_sha256')):
        if hashes[str(candidate/name)] != report.get(key):
            raise ValueError('Checkpoint manifest checksum changed')
    if hashes[str(stage/'database.db')] != complete.get('database_sha256'):
        raise ValueError('Raw matching database differs from completion marker')
    if any(Path(str(stage/'database.db')+suffix).exists() and Path(str(stage/'database.db')+suffix).stat().st_size
           for suffix in ('-wal', '-journal')):
        raise ValueError('Raw database still has a live journal')
    model = candidate/'sparse/0'
    files = report.get('model_sha256', {})
    if not {'cameras.bin', 'images.bin', 'points3D.bin'} <= set(files):
        raise ValueError('Incomplete checkpoint model hashes')
    for name, sha in files.items():
        path = model/name
        if Path(name).name != name or digest(path) != sha:
            raise ValueError('Checkpoint model checksum changed')
        paths.append(path)
        hashes[str(path)] = sha
    return model, records, report, hashes, snapshot(paths)


def read_keypoints(db, ident):
    row = db.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?', (ident,)).fetchone()
    if row is None or row[1] < 2:
        raise ValueError('Missing or invalid query/reference keypoints')
    result = np.frombuffer(row[2], np.float32).reshape(row[0], row[1])[:, :2].astype(float)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite keypoints')
    return result


def estimate_fixed_pose(xy, xyz, camera, *, maximum_error=3.):
    before = camera.params.copy()
    estimation = pc.AbsolutePoseEstimationOptions()
    estimation.estimate_focal_length = False
    estimation.ransac.max_error = maximum_error
    estimation.ransac.min_num_trials = 50
    estimation.ransac.max_num_trials = 2000
    estimation.ransac.random_seed = 71
    estimation.ransac.num_threads = 1
    refinement = pc.AbsolutePoseRefinementOptions()
    refinement.refine_focal_length = refinement.refine_extra_params = False
    refinement.max_num_iterations = 50
    fit = pc.estimate_and_refine_absolute_pose(xy, xyz, camera, estimation, refinement)
    if not np.array_equal(before, camera.params):
        raise RuntimeError('PnP unexpectedly changed calibration')
    if fit is None or not np.isfinite(fit['cam_from_world'].matrix()).all():
        return None
    return fit


def pose_payload(pose):
    return dict(center=pose.inverse().translation.tolist(), cam_from_world=pose.matrix().tolist())


def pose_delta(a, b):
    if a is None or b is None:
        return None
    distance = float(np.linalg.norm(a.inverse().translation-b.inverse().translation))
    angle = float(np.degrees((b.rotation*a.rotation.inverse()).angle()))
    return dict(distance_map_units=distance,rotation_change_deg=angle)


def relative_step(a, b, dt):
    delta=pose_delta(a,b)
    if delta is None:
        return None
    return dict(delta,speed_map_units_per_second=delta['distance_map_units']/dt,
                rotation_deg_per_second=delta['rotation_change_deg']/dt)


def run(args):
    started = time.monotonic()
    candidate, stage, output = args.input.resolve(), args.stage.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(candidate) or output.is_relative_to(stage):
        raise ValueError('Output must be a new report outside both read-only inputs')
    if (not np.isfinite([args.start, args.end]).all() or args.end < args.start
            or args.minimum_correspondences < 30 or not 2 <= args.max_references <= 12
            or args.max_queries < 1 or not np.isfinite(args.maximum_point_error) or args.maximum_point_error < 0):
        raise ValueError('Invalid window/bounds; production PnP requires at least30 correspondences')
    cv2.setNumThreads(1)
    model, records, source_report, hashes, watched = validate_inputs(candidate, stage)
    meta = {r['name']: r for r in records}
    rows = sorted((r for r in records if r['source'] == args.source and args.start <= float(r['time']) <= args.end),
                  key=lambda r: float(r['time']))
    if not rows or len(rows) > args.max_queries:
        raise ValueError('Empty window or too many rows; narrow the window explicitly, never silently subsample')
    if any(float(b['time']) <= float(a['time']) for a, b in zip(rows, rows[1:])):
        raise ValueError('Window timestamps must increase strictly')
    queries = [r['name'] for r in rows]
    index = read_image_index(model/'images.bin')
    if not set(index) <= set(meta) or len(index) != source_report['registered']:
        raise ValueError('Model registered image inventory does not match the manifest')
    cameras = read_cameras(model/'cameras.bin')
    source_cameras = defaultdict(set)
    for name, item in index.items():
        source_cameras[meta[name]['source']].add(item['camera_id'])
    with closing(sqlite3.connect((stage/'database.db').as_uri()+'?mode=ro', uri=True, timeout=3)) as db:
        ids = {name: ident for ident, name in db.execute('SELECT image_id,name FROM images')}
        if set(ids) != set(meta):
            raise ValueError('Database inventory differs from training manifest')
        names = {ident: name for name, ident in ids.items()}
        query_ids = {ids[name] for name in queries}
        pools = defaultdict(list)
        for pid, count, config in db.execute('SELECT pair_id,rows,config FROM two_view_geometries WHERE rows>=15 AND config>=2'):
            a, b = divmod(pid, PAIR_BASE)
            for q, r in ((a, b), (b, a)):
                if q in query_ids and r in names:
                    pools[names[q]].append((count, names[r], config))
        refs = {q: choose_references(q, pools[q], meta, index, maximum=args.max_references) for q in queries}
        wanted = set(queries) | {name for values in refs.values() for name in values}
        images = read_selected_images(model/'images.bin', wanted, require_all=False)
        keypoints = {}
        for name in wanted:
            xy = read_keypoints(db, ids[name])
            if name in images and (ids[name] != images[name]['image_id']
                    or xy.shape != images[name]['data']['xy'].shape
                    or not np.allclose(xy, images[name]['data']['xy'], atol=1e-5, rtol=0)):
                raise ValueError('Model/database feature-index mismatch: '+name)
            if name in queries:
                keypoints[name] = xy
        pairings = {q: {r: read_matches(db, ids, q, r) for r in refs[q]} for q in queries}
    needed = set()
    for q in queries:
        for ref, (pairs, _) in pairings[q].items():
            if pairs.size and (int(pairs[:, 0].max()) >= len(keypoints[q]) or int(pairs[:, 1].max()) >= len(images[ref]['data'])):
                raise ValueError('Match indices outside original feature arrays')
            needed.update(int(p) for p in images[ref]['data']['point'][pairs[:, 1]] if p >= 0)
    points, scanned = read_selected_points(model/'points3D.bin', needed)
    results, old_poses, proposed = [], {}, {}
    for q in queries:
        old = images[q]['pose'] if q in images else None
        old_poses[q] = old
        entry = dict(name=q, source=args.source, time_s=float(meta[q]['time']),
                     old_registered=old is not None, old_pose=pose_payload(old) if old is not None else None,
                     fit_returned=False, proposal_geometrically_supported=False)
        selected, stats = cross_correspondences(q, refs[q], pairings[q], images, points, meta,
                                                maximum_point_error=args.maximum_point_error)
        entry.update(selection=stats, correspondences=selected)
        reference_evidence = []
        for ref in refs[q]:
            reference_evidence.append(dict(name=ref, source=meta[ref]['source'], time_s=float(meta[ref]['time']),
                verified_pair_inliers=len(pairings[q][ref][0]), pair_configuration=pairings[q][ref][1],
                registered_3d_observations=int((images[ref]['data']['point'] >= 0).sum()),
                selected_correspondences=sum(ref in x['references'] for x in selected)))
        entry['reference_evidence'] = reference_evidence
        cam_id = images[q]['camera_id'] if q in images else (
            next(iter(source_cameras[args.source])) if len(source_cameras[args.source]) == 1 else None)
        if cam_id is None or cam_id not in cameras:
            entry['reason'] = 'unknown_query_camera_group'
            results.append(entry)
            continue
        camera = cameras[cam_id]
        entry['camera'] = dict(camera_id=cam_id, model=camera.model_name, width=camera.width, height=camera.height,
                               params=camera.params.tolist(), inferred_from_unique_recording_group=q not in images)
        xy = np.array([keypoints[q][x['query_index']] for x in selected], float).reshape(-1, 2)
        xyz = np.array([points[x['point3D_id']]['xyz'] for x in selected], float).reshape(-1, 3)
        entry['input_coverage'] = coverage(xy, camera)
        entry['old_reprojection'] = evaluation(old, xy, xyz, camera) if old is not None else None
        for evidence in reference_evidence:
            subset=np.array([evidence['name'] in x['references'] for x in selected],bool)
            evidence['old_reprojection']=evaluation(old,xy[subset],xyz[subset],camera) if old is not None else None
        fit = estimate_fixed_pose(xy, xyz, camera) if len(selected) >= args.minimum_correspondences else None
        if fit is None:
            entry['reason'] = ('insufficient_novel_cross_recording_correspondences' if len(selected) < args.minimum_correspondences
                               else 'ransac_failed_or_nonfinite_pose')
        else:
            pose, mask = fit['cam_from_world'], np.asarray(fit['inlier_mask'], bool)
            proposed[q] = pose
            inlier_eval = evaluation(pose, xy[mask], xyz[mask], camera)
            span = inlier_eval['coverage']['normalized_span'] if mask.any() else None
            supported = (int(mask.sum()) >= 30 and inlier_eval.get('positive_depth_fraction', 0) >= .98
                         and inlier_eval['coverage']['grid_8x4_cells'] >= 6
                         and span is not None and span[0] >= .15 and span[1] >= .1)
            entry.update(fit_returned=True, proposal_geometrically_supported=bool(supported),
                proposed_pose=pose_payload(pose), pnp_inliers=int(mask.sum()),
                pnp_inlier_indices=np.flatnonzero(mask).tolist(), proposed_reprojection=evaluation(pose, xy, xyz, camera),
                proposed_inlier_reprojection=inlier_eval,
                old_to_proposed=pose_delta(old, pose))
            for evidence in reference_evidence:
                subset = np.array([evidence['name'] in x['references'] for x in selected], bool)
                evidence.update(pnp_inlier_correspondences=int((subset & mask).sum()),
                    old_reprojection=evaluation(old, xy[subset], xyz[subset], camera) if old is not None else None,
                    proposed_reprojection=evaluation(pose, xy[subset], xyz[subset], camera))
        results.append(entry)
        print(f'[cross-recording] {q}: {len(selected)} correspondences, {entry.get("pnp_inliers", 0)} inliers', flush=True)
    edges = []
    for a, b in zip(rows, rows[1:]):
        dt = float(b['time'])-float(a['time'])
        edges.append(dict(a=a['name'], b=b['name'], elapsed_s=dt,
            old=relative_step(old_poses[a['name']], old_poses[b['name']], dt),
            proposed=relative_step(proposed.get(a['name']), proposed.get(b['name']), dt)))
    if snapshot([Path(p) for p in watched]) != watched:
        raise RuntimeError('Input changed while reading; report will not be written')
    report = dict(snapshot_utc=datetime.now(timezone.utc).isoformat(), manifest_hash=source_report['manifest_hash'],
        implementation=dict(pycolmap_version=pc.__version__,script_sha256=digest(Path(__file__)),
                            stream_helper_sha256=digest(Path(__file__).with_name('probe_single_frame_pnp_20261203.py'))),
        training_sources=source_report['training_sources'], held_out_sources=source_report.get('held_out_sources', []),
        input_hashes=hashes, input_model=str(model), raw_matching_stage=str(stage),
        requested_window=dict(source=args.source, start=args.start, end=args.end), sampled_window_rows=len(rows),
        fit_returned_count=sum(x['fit_returned'] for x in results),
        geometrically_supported_count=sum(x['proposal_geometrically_supported'] for x in results),
        settings=dict(max_references=args.max_references, minimum_correspondences=args.minimum_correspondences,
            maximum_point_error_px=args.maximum_point_error, minimum_reference_votes=2,
            ransac_max_error_px=3., ransac_max_trials=2000,
            proposal_support_gate=dict(min_inliers=30, min_positive_depth_fraction=.98,
                                       min_8x4_cells=6, min_normalized_span=[.15, .1])),
        reference_policy='Other training recordings only; match support ranked, recording round-robin, >=0.4s reference separation; no query-position selection.',
        point_headers_scanned=scanned, retained_points=len(points), retained_images=len(images),
        queries=results, consecutive_window_steps=edges, elapsed_s=time.monotonic()-started,
        internal_constraint_probe=True, independent_accuracy_evaluation=False, metric_scale_verified=False,
        proposal_only=True, pose_written=False, database_modified=False, map_published=False,
        limitations=['The 3D structure was fitted to all training recordings, including the query recording.',
            'Cross-recording reference poses/points can share global distortion; PnP support is not independent world accuracy.',
            'Per-reference reprojections reuse fit evidence, not an independent test.',
            'No pose is selected by continuity, smoothed, interpolated, replaced, or published.',
            'Unknown samples remain in the window. Too few novel points does not prove that scene coverage is absent.',
            'Distances are reconstruction units, not verified metres. Support thresholds are diagnostic only.'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x',encoding='utf-8') as handle:
        json.dump(report,handle,indent=2,ensure_ascii=False,allow_nan=False)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Completed candidate directory containing sparse/0 and its marker')
    parser.add_argument('--stage', type=Path, required=True, help='Completed raw matched stage with the same manifest')
    parser.add_argument('--source', required=True)
    parser.add_argument('--start', type=float, required=True)
    parser.add_argument('--end', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-references', type=int, default=10)
    parser.add_argument('--max-queries', type=int, default=80)
    parser.add_argument('--minimum-correspondences', type=int, default=30)
    parser.add_argument('--maximum-point-error', type=float, default=2.)
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({k: report[k] for k in ('sampled_window_rows', 'fit_returned_count', 'geometrically_supported_count', 'elapsed_s')}), flush=True)
    print(args.output.resolve(), flush=True)


if __name__ == '__main__':
    main()
