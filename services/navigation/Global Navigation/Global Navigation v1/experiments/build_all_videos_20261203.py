"""Stage all 17 RGB recordings; never publish or change the runtime map.

This first candidate deliberately shares the old 960x540 pinhole calibration
and fixes 3,141 old camera poses. Equal image sizes DO NOT verify equal FOV or
calibration. Registration and continuity statistics are diagnostic, not accuracy.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

import cv2
import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[4]
STAGE = ROOT / '.cache/all_videos_20261203/reconstruction'
NEW = ROOT / '.cache/all_videos_20261203/new_sources'
PRIOR = ROOT / '.cache/anchor_route_samples/reconstruction'
BASE = WORKSPACE / 'maps/all_recordings_tv_pillar_v7'
ANCHOR = STAGE / 'anchor/sparse/0'
CANDIDATE = ROOT / '.cache/all_videos_20261203/candidates/anchored'
PAIR_BASE = 2147483647
SOURCE_ORDER = [f'route_sample{i}.mp4' for i in range(1, 6)] + [
    'map_turn_around.mp4', 'video5.mp4', 'video6.mp4', 'video1.mp4',
    'video2.mp4', 'video3.mp4', 'video4.mp4', 'map_slow.mp4',
    'map_slow_around.mp4', 'map_pillar.mp4', 'map_tv.mp4', 'video7.mp4']
PAIR_OPTIONS = dict(same_source_candidates=3, cross_source_candidates=2,
                    ensure_cross_source=True, sequential_steps=(1, 2, 4, 8, 16))
sys.path.insert(0, str(ROOT / 'app'))
from builder import multi_geometry as geometry
from builder.trajectory_quality import trajectory_diagnostics


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['name', 'frame', 'time', 'source', 'source_id'])
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def readonly(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)) as db:
        yield db


@contextmanager
def writable(path):
    with closing(sqlite3.connect(path)) as db, db:
        yield db


def feature_fingerprint(path, expected_names):
    """Hash logical raw features; SQLite checkpoint/header changes are irrelevant."""
    value = hashlib.sha256()
    with readonly(path) as db:
        names = {n for (n,) in db.execute('SELECT name FROM images')}
        counts = [db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
                  for table in ('keypoints','descriptors')]
        if names != set(expected_names) or any(n != len(names) for n in counts):
            raise ValueError(f'Feature extraction is not complete or manifest differs: {path}')
        for camera in db.execute('SELECT camera_id,model,width,height,params,prior_focal_length FROM cameras ORDER BY camera_id'):
            value.update(json.dumps([*camera[:4],camera[4].hex(),camera[5]]).encode())
        query = ('SELECT i.image_id,i.name,i.camera_id,k.rows,k.cols,k.data,d.type,d.rows,d.cols,d.data '
                 'FROM images i LEFT JOIN keypoints k USING(image_id) LEFT JOIN descriptors d USING(image_id) ORDER BY i.image_id')
        for row in db.execute(query):
            if row[3] is None or row[6] is None or row[3] != row[7]:
                raise ValueError(f'Feature extraction is not complete: {row[1]}')
            value.update(json.dumps([*row[:5],*row[6:9]]).encode())
            for blob in (row[5],row[9]):
                value.update((-1 if blob is None else len(blob)).to_bytes(8,'little',signed=True))
                if blob is not None:
                    value.update(blob)
    return value.hexdigest()


def link_or_copy(source, target):
    source, target = Path(source), Path(target)
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.exists():
        if not os.path.samefile(source, target) and (
                source.stat().st_size != target.stat().st_size or digest(source) != digest(target)):
            raise ValueError(f'Existing image does not match source: {target}')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def guard_marker(path, manifest_hash, **expected):
    if not Path(path).exists():
        return None
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if value.get('manifest_hash') != manifest_hash or any(value.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Stale experiment marker: {path}; use a separate stage for changed inputs/options')
    return value


def collect_manifest(prior=PRIOR, base=BASE, new=NEW):
    previous = read_rows(prior / 'frames.csv')
    pillar = [row for row in read_rows(base / 'sources.csv') if row['source'] == 'map_pillar.mp4']
    fresh = read_rows(new / 'frames.csv')
    if len(pillar) != 291 or {r['source'] for r in fresh} != set(SOURCE_ORDER[2:5]):
        raise ValueError('Expected all 291 pillar samples and completed frame lists for route3/4/5')
    rows, origins = [], {}
    for origin, source_rows in ((prior, previous), (base, pillar), (new, fresh)):
        for row in source_rows:
            name = row['name']
            if name in origins:
                raise ValueError(f'Duplicate image name in source manifests: {name}')
            if Path(name).name != name or row['source'] not in SOURCE_ORDER:
                raise ValueError(f'Unexpected source/image name: {row}')
            frame, stamp = int(row['frame']), float(row['time'])
            if frame < 0 or not np.isfinite(stamp) or stamp < 0:
                raise ValueError(f'Invalid source timestamp/frame: {row}')
            origins[name] = origin / 'images' / name
            rows.append(dict(name=name, frame=frame, time=stamp, source=row['source'],
                             source_id=SOURCE_ORDER.index(row['source'])))
    rows.sort(key=lambda row: (row['source_id'], row['time'], row['frame']))
    if {r['source'] for r in rows} != set(SOURCE_ORDER):
        raise ValueError('All 17 source recordings must occur in the frame manifest')
    for source in SOURCE_ORDER:
        times = [r['time'] for r in rows if r['source'] == source]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError(f'Duplicate/non-increasing source times: {source}')
    return rows, origins, fresh


def import_raw_features(source, destination, names):
    """Import SIFT rows with new IDs; reruns verify every byte and frame link.

    Input/destination are sqlite connections. No matches or calibrated geometry
    from the fresh source are imported. Caller controls the transaction.
    """
    cameras = {r[0]: r[1:] for r in source.execute('SELECT camera_id,width,height FROM cameras')}
    dest_camera = destination.execute('SELECT width,height FROM cameras WHERE camera_id=1').fetchone()
    if dest_camera != (960, 540) or destination.execute(
            'SELECT ref_sensor_id,ref_sensor_type FROM rigs WHERE rig_id=1').fetchone() != (1, 0):
        raise ValueError('Expected 960x540 baseline camera1 and reference camera rig1')
    source_images = {name: (ident, camera) for ident, name, camera in source.execute(
        'SELECT image_id,name,camera_id FROM images')}
    if set(source_images) != set(names):
        raise ValueError('New database image names and new frame manifest differ')
    next_id = destination.execute('SELECT COALESCE(MAX(image_id),0) FROM images').fetchone()[0]
    next_frame = destination.execute('SELECT COALESCE(MAX(frame_id),0) FROM frames').fetchone()[0]
    report = []
    for name in names:
        source_id, camera = source_images[name]
        if cameras.get(camera) != (960, 540):
            raise ValueError(f'Fresh features are not in 960x540 pixel coordinates: {name}')
        kp = source.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?', (source_id,)).fetchone()
        desc = source.execute('SELECT type,rows,cols,data FROM descriptors WHERE image_id=?', (source_id,)).fetchone()
        if kp is None or desc is None or kp[0] != desc[1] or desc[0] != 0 or desc[2] != 128:
            raise ValueError(f'Incomplete or non-SIFT feature rows: {name}')
        if kp[1] not in (2, 4, 6) or len(kp[2] or b'') != kp[0]*kp[1]*4 or len(desc[3] or b'') != desc[1]*desc[2]:
            raise ValueError(f'Invalid feature BLOB dimensions: {name}')
        xy = np.frombuffer(kp[2] or b'', np.float32).reshape(kp[0], kp[1])[:, :2]
        if not np.isfinite(xy).all() or (xy < 0).any() or (xy >= [960, 540]).any():
            raise ValueError(f'Keypoints violate pixel-coordinate contract: {name}')
        found = destination.execute('SELECT image_id,camera_id FROM images WHERE name=?', (name,)).fetchone()
        if found:
            ident, camera_id = found
            if camera_id != 1 or destination.execute(
                    'SELECT rows,cols,data FROM keypoints WHERE image_id=?', (ident,)).fetchone() != kp or destination.execute(
                    'SELECT type,rows,cols,data FROM descriptors WHERE image_id=?', (ident,)).fetchone() != desc:
                raise ValueError(f'Rerun feature identity mismatch: {name}')
            frames = destination.execute('SELECT f.rig_id,d.sensor_id,d.sensor_type FROM frame_data d '
                                         'JOIN frames f USING(frame_id) WHERE d.data_id=?', (ident,)).fetchall()
            if frames != [(1, 1, 0)]:
                raise ValueError(f'Unexpected existing frame/rig association: {name}')
        else:
            next_id += 1
            next_frame += 1
            ident = next_id
            destination.execute('INSERT INTO images(image_id,name,camera_id) VALUES(?,?,1)', (ident, name))
            destination.execute('INSERT INTO frames(frame_id,rig_id) VALUES(?,1)', (next_frame,))
            destination.execute('INSERT INTO frame_data(frame_id,data_id,sensor_id,sensor_type) VALUES(?,?,1,0)', (next_frame, ident))
            destination.execute('INSERT INTO keypoints(image_id,rows,cols,data) VALUES(?,?,?,?)', (ident, *kp))
            destination.execute('INSERT INTO descriptors(image_id,type,rows,cols,data) VALUES(?,?,?,?,?)', (ident, *desc))
        report.append(dict(name=name, source_image_id=source_id, image_id=ident, keypoints=kp[0]))
    if list(destination.execute('PRAGMA foreign_key_check')):
        raise ValueError('Imported database violates foreign-key references')
    return report


def prepare():
    if not (NEW/'features.complete').is_file():
        raise RuntimeError(f'Fresh SIFT extraction is not complete; wait for {NEW / "features.complete"}')
    records, origins, fresh = collect_manifest()
    fresh_names = {r['name'] for r in fresh}
    feature_hashes = {str(NEW/'database.db'): feature_fingerprint(NEW/'database.db',fresh_names),
                     str(PRIOR/'database.db'): feature_fingerprint(PRIOR/'database.db',set(origins)-fresh_names)}
    watched = [PRIOR/'frames.csv', BASE/'sources.csv', NEW/'frames.csv', NEW/'features.complete', NEW/'preparation_audit.json']
    inventory = ROOT / 'results/all_videos_20261203/input_inventory.json'
    media = json.loads(inventory.read_text(encoding='utf-8'))
    source_hashes = {r['name']: r['sha256'] for r in media['selected']}
    if set(source_hashes) != set(SOURCE_ORDER):
        raise ValueError('Input inventory must list exactly all 17 original recordings')
    identity = dict(version=1, records=records, sources=source_hashes,
                    input_hashes={str(p): digest(p) for p in watched},
                    feature_hashes=feature_hashes,
                    calibration_policy='baseline_shared_old_K_unverified',
                    anchor_hashes={p.name: digest(p) for p in (PRIOR/'anchor/sparse/0').glob('*.bin')})
    manifest_hash = signature(identity)
    STAGE.mkdir(parents=True, exist_ok=True)
    guard = STAGE/'inputs.json'
    if guard.exists():
        guard_marker(guard, manifest_hash)
    elif (STAGE/'database.db').exists():
        raise ValueError('Stage database exists without an input guard; refusing implicit reuse')
    else:
        save_json(guard, dict(manifest_hash=manifest_hash, **identity))
    database = STAGE/'database.db'
    if not database.exists():
        print('[all] Snapshotting prior raw-feature database', flush=True)
        temporary = STAGE/'database.snapshot.db'
        with readonly(PRIOR/'database.db') as source, writable(temporary) as target:
            source.backup(target)
        temporary.replace(database)
    with readonly(NEW/'database.db') as source, writable(database) as target:
        imports = import_raw_features(source, target, [r['name'] for r in fresh])
        names = {r[0] for r in target.execute('SELECT name FROM images')}
        if names != set(origins):
            raise ValueError('Staged database and complete 17-source manifest differ')
    for name, source in origins.items():
        link_or_copy(source, STAGE/'images'/name)
    for source in (PRIOR/'anchor/sparse/0').iterdir():
        if source.is_file():
            link_or_copy(source, ANCHOR/source.name)
    anchor = pc.Reconstruction(ANCHOR)
    old = [im for im in anchor.images.values() if im.has_pose]
    if len(old) != 3141 or any(im.name.startswith(('pl_', 's000_', 's001_', 's002_', 's003_', 's004_')) for im in old):
        raise ValueError('Expected unchanged old-only 3141-camera anchor')
    write_rows(STAGE/'frames.csv', records)
    write_rows(STAGE/'sources.csv', records)
    save_json(STAGE/'import_audit.json', dict(manifest_hash=manifest_hash, imported=imports,
              source_counts=dict(Counter(r['source'] for r in records)), excluded_sources=[], held_out_sources=[],
              camera_policy='All images share old camera1; equal dimensions do not verify equal FOV/calibration.'))
    save_json(STAGE/'prepared.complete', dict(manifest_hash=manifest_hash, frames=len(records)))
    print(f'[all] Prepared {len(records)} images from all 17 sources; no runtime publication', flush=True)
    return records, manifest_hash


def make_pairs(records, manifest_hash):
    options_hash = signature(PAIR_OPTIONS)
    marker = guard_marker(STAGE/'pairs.complete', manifest_hash, options_hash=options_hash)
    pairfile = STAGE/'pending_pairs.txt'
    if marker:
        if digest(pairfile) != marker['pending_sha256']:
            raise ValueError('Pending pair list changed after generation')
        return pairfile
    tuples = [(r['name'], int(r['frame']), float(r['time']), r['source'], int(r['source_id'])) for r in records]
    by_source = defaultdict(list)
    for i, row in enumerate(records):
        by_source[row['source']].append(i)
    queries = [i for src in SOURCE_ORDER[:5]+['map_pillar.mp4'] for i in by_source[src][::2]]
    candidates = geometry._make_pairs(tuples, STAGE, query_indices=queries, **PAIR_OPTIONS)
    with readonly(STAGE/'database.db') as db:
        ids = {n: i for i, n in db.execute('SELECT image_id,name FROM images')}
        existing = {i for (i,) in db.execute('SELECT pair_id FROM two_view_geometries')}
    pairs = [line.split() for line in candidates.read_text(encoding='utf-8').splitlines() if line.strip()]
    pending = [(a,b) for a,b in pairs if min(ids[a],ids[b])*PAIR_BASE+max(ids[a],ids[b]) not in existing]
    pairfile.write_text(''.join(f'{a} {b}\n' for a,b in pending), encoding='utf-8')
    save_json(STAGE/'pairs.complete', dict(manifest_hash=manifest_hash, options_hash=options_hash,
              candidate_pairs=len(pairs), pending_pairs=len(pending), query_images=len(queries),
              pending_sha256=digest(pairfile), candidate_sha256=digest(candidates)))
    print(f'[all] {len(pending)} new pairs; {len(pairs)-len(pending)} already geometrically evaluated', flush=True)
    return pairfile


def match(records, manifest_hash, pairfile):
    pair_hash = digest(pairfile)
    marker = guard_marker(STAGE/'matching.complete', manifest_hash, pending_sha256=pair_hash)
    if marker:
        return
    lines = pairfile.read_text(encoding='utf-8').splitlines()
    batches = STAGE/'match_batches'
    batches.mkdir(exist_ok=True)
    with readonly(STAGE/'database.db') as db:
        ids = {n: i for i,n in db.execute('SELECT image_id,name FROM images')}
    for number, start in enumerate(range(0, len(lines), 2000)):
        text = '\n'.join(lines[start:start+2000])+'\n'
        batch_hash = hashlib.sha256(text.encode()).hexdigest()
        done = batches/f'{number:04d}.complete'
        if guard_marker(done, manifest_hash, pending_sha256=pair_hash, batch_sha256=batch_hash):
            continue
        path = batches/f'{number:04d}.txt'
        path.write_text(text, encoding='utf-8')
        print(f'[all] Matching batch {number+1}/{(len(lines)+1999)//2000}', flush=True)
        geometry._match(STAGE, path)
        wanted = {min(ids[a],ids[b])*PAIR_BASE+max(ids[a],ids[b]) for a,b in (line.split() for line in lines[start:start+2000])}
        with readonly(STAGE/'database.db') as db:
            existing = {i for (i,) in db.execute('SELECT pair_id FROM two_view_geometries')}
        if wanted-existing:
            raise RuntimeError(f'Matcher did not finish {len(wanted-existing)} pairs in batch {number}')
        save_json(done, dict(manifest_hash=manifest_hash, pending_sha256=pair_hash, batch_sha256=batch_hash, pairs=len(wanted)))
    sources = {r['name']: r['source'] for r in records}
    by_id = {ident: sources[name] for name,ident in ids.items()}
    counts = defaultdict(lambda: Counter())
    with readonly(STAGE/'database.db') as db:
        for pair_id, count in db.execute('SELECT pair_id,rows FROM two_view_geometries'):
            a,b = pair_id//PAIR_BASE, pair_id%PAIR_BASE
            key = ' | '.join(sorted((by_id[a], by_id[b])))
            counts[key]['evaluated'] += 1
            counts[key]['inliers_ge_15'] += count >= 15
            counts[key]['inliers_ge_24'] += count >= 24
    audit = dict(manifest_hash=manifest_hash, pending_sha256=pair_hash,
                 source_pair_counts={k: dict(v) for k,v in sorted(counts.items())})
    save_json(STAGE/'matching_audit.json', audit)
    save_json(STAGE/'matching.complete', dict(manifest_hash=manifest_hash, pending_sha256=pair_hash, new_pairs=len(lines)))


def solve(records, manifest_hash):
    options_tag = 'fixed3141_sharedK_threads6_abs30error4_local30_global35_v1'
    marker = guard_marker(CANDIDATE/'solve.json', manifest_hash, options_tag=options_tag)
    if marker:
        if not all((CANDIDATE/'sparse/0'/name).is_file() for name in ('cameras.bin','images.bin','points3D.bin')):
            raise ValueError('Completed model artifacts are missing')
        return
    anchor = pc.Reconstruction(ANCHOR)
    old = {im.image_id: im for im in anchor.images.values() if im.has_pose}
    opts = pc.IncrementalPipelineOptions()
    opts.num_threads = opts.mapper.num_threads = 6
    opts.random_seed = opts.mapper.random_seed = 71
    opts.fix_existing_frames = opts.mapper.fix_existing_frames = True
    opts.multiple_models = False
    opts.ba_use_gpu = opts.extract_colors = False
    opts.ba_refine_focal_length = opts.ba_refine_principal_point = opts.ba_refine_extra_params = False
    opts.mapper.abs_pose_refine_focal_length = opts.mapper.abs_pose_refine_extra_params = False
    opts.mapper.abs_pose_min_num_inliers = 30
    opts.mapper.abs_pose_max_error = 4.
    opts.ba_local_max_num_iterations = 30
    opts.ba_global_max_num_iterations = 35
    opts.ba_local_max_refinements = opts.ba_global_max_refinements = 1
    opts.ba_global_frames_ratio = 1.5
    opts.ba_global_points_ratio = 1.7
    opts.structure_less_registration_fallback = False
    opts.image_names = {r['name'] for r in records}
    # Preserve interrupted attempts. Loading a partial snapshot as an input
    # would also fix its new cameras, changing this baseline's intended policy.
    attempt = CANDIDATE/f'attempt-{time.time_ns()}'
    attempt.mkdir(parents=True)
    (attempt/'models').mkdir()
    opts.snapshot_path = attempt/'snapshots'
    opts.snapshot_path.mkdir()
    opts.snapshot_frames_freq = 300
    count, started = 0, time.monotonic()
    def progress():
        nonlocal count
        count += 1
        if count % 50 == 0:
            print(f'[all] Registered {count} events; {time.monotonic()-started:.0f}s', flush=True)
    models = pc.incremental_mapping(STAGE/'database.db', STAGE/'images', attempt/'models',
                                    options=opts, input_path=ANCHOR, next_image_callback=progress)
    if not models:
        raise RuntimeError('No anchored candidate returned; diagnostics retained')
    rec = max(models.values(), key=lambda model: model.num_reg_images())
    missing = [i for i in old if i not in rec.images or not rec.image(i).has_pose]
    if missing:
        raise ValueError(f'Lost {len(missing)} fixed anchor cameras')
    delta = max(float(np.abs(im.cam_from_world().matrix()-rec.image(i).cam_from_world().matrix()).max()) for i,im in old.items())
    if delta > 1e-7:
        raise ValueError(f'Fixed-anchor pose invariant failed: {delta}')
    final = CANDIDATE/'sparse/0'
    final.mkdir(parents=True, exist_ok=True)
    rec.write(final)
    if (ANCHOR/'vertical.json').exists():
        shutil.copy2(ANCHOR/'vertical.json', final/'vertical.json')
    per_source, training = {}, []
    for source in SOURCE_ORDER:
        rows = [r for r in records if r['source'] == source]
        tuples = [(r['name'], int(r['frame']), float(r['time']), source, r['source_id']) for r in rows]
        accepted = [r for r in rows if (im := rec.find_image_with_name(r['name'])) is not None and im.has_pose]
        training.append(dict(file=source, sampled=len(rows), registered=len(accepted)))
        per_source[source] = (trajectory_diagnostics(rec, tuples) if len(accepted) >= 3 else
                              dict(registered=len(accepted), usable_continuity=False, reason='fewer_than_3_registered_poses'))
    quality = dict(per_source=per_source, usable_continuity=all(q['usable_continuity'] for q in per_source.values()),
                   severe_jump_count=sum(q.get('severe_jump_count',0) for q in per_source.values()),
                   limitation='Screening only; no absolute scale, metric truth, traversability, or held-out validation')
    save_json(CANDIDATE/'trajectory_quality.json', quality)
    report = dict(manifest_hash=manifest_hash, options_tag=options_tag, training_sources=training,
                  excluded_sources=[], held_out_sources=[], registered=rec.num_reg_images(),
                  landmarks=rec.num_points3D(), mean_reprojection_px=rec.compute_mean_reprojection_error(),
                  old_anchor_registered=len(old), maximum_old_camera_matrix_change=delta,
                  intrinsics=next(iter(rec.cameras.values())).params.tolist(),
                  calibration_policy='Old shared pinhole K fixed; identical FOV/calibration across videos has NOT been verified',
                  solve_elapsed_s=time.monotonic()-started, trajectory=quality,
                  runtime_published=False, candidate_directory=str(final), attempt_directory=str(attempt))
    save_json(CANDIDATE/'solve.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--through', choices=('prepare','pairs','match','solve'), default='prepare')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    records, manifest_hash = prepare()
    if args.through == 'prepare':
        return
    pairfile = make_pairs(records, manifest_hash)
    if args.through == 'pairs':
        return
    match(records, manifest_hash, pairfile)
    if args.through == 'solve':
        solve(records, manifest_hash)


if __name__ == '__main__':
    main()
