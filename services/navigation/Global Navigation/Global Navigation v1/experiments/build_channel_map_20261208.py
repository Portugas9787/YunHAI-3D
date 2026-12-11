"""Extend the exact 16-source baseline with route_sample6, then release all poses in BA.

Stages are separate processes to release the full correspondence graph before BA.
Never decodes, indexes or fits video7/video8; their bytes are hashed for exclusion.
All outputs are new paths. No current-map pointer or baseline artifact is modified.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gc
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

import cv2
import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from builder import multi_geometry as geometry
from build_all_videos_20261203 import digest, signature, save_json, import_raw_features, readonly, feature_fingerprint
from prepare_holdout_20261204 import read_records, write_records
from position_all_videos_20261203 import summarize_model
from refine_positioning_20261203 import pcg_options, filter_geometry
from reregister_positioning_20261203 import registration_options
from retriangulate_positioning_20261203 import triangulation_options

WORK = ROOT / '.cache/channel_navigation_20261208'
RAW = WORK / 'reconstruction'
NEW = WORK / 'sample6'
BASE = ROOT / 'map/all_recordings_16_holdout_video7_roads15_20261204'
OLD = ROOT / '.cache/holdout_video7_20261204/reconstruction'
ANCHOR = ROOT / '.cache/holdout_video7_20261204/candidates/reregistered_initial/sparse/0'
HELDOUT = {'video7.mp4', 'video8.mp4'}


def load(path):
    return json.loads(Path(path).read_bytes())


def require_training_partition(records, sources, heldout):
    if set(heldout) != HELDOUT:
        raise ValueError('Both video7 and video8 must be explicitly excluded')
    if set(sources) & HELDOUT or {r['source'] for r in records} != set(sources):
        raise ValueError('Forbidden source or manifest/source disagreement')
    if set(sources.values()) & set(heldout.values()) or len(set(sources.values())) != len(sources):
        raise ValueError('A source hash aliases another training or held-out recording')
    if len({r['name'] for r in records}) != len(records):
        raise ValueError('Duplicate sampled image identity')


def only_new_pairs(lines, new_names):
    return sorted({' '.join(sorted(line.split())) for line in lines
                   if len(line.split()) == 2 and set(line.split()) & new_names})


def model_hashes(model):
    return {p.name: digest(p) for p in sorted(Path(model).glob('*.bin'))}


def cache_from_disposable_copy(source, destination, image_names):
    """Native Database.open writes SQLite header counters even when only reading."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise ValueError('Native cache requires a fresh, independent database copy')
    for suffix in ('-wal', '-journal'):
        sidecar = Path(str(source)+suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError('Sealed source has an active SQLite sidecar')
    before = digest(source)
    shutil.copy2(source, destination)
    if digest(destination) != before:
        raise ValueError('Native database snapshot is not byte-identical')
    opts = pc.DatabaseCacheOptions()
    opts.min_num_matches = 15
    opts.load_all_images = True
    opts.image_names = image_names
    with pc.Database.open(destination) as db:
        cache = pc.DatabaseCache.create(db, opts)
    if digest(source) != before:
        raise ValueError('Sealed raw database changed during cache loading')
    return cache, dict(sealed_database_sha256=before, native_copy_sha256=digest(destination),
                       native_copy=str(destination), native_version=pc.__version__)


def checked_inputs():
    info = load(RAW / 'inputs.json')
    if signature({k: v for k, v in info.items() if k != 'manifest_hash'}) != info['manifest_hash']:
        raise ValueError('Candidate training identity changed')
    rows = read_records(RAW / 'frames.csv')
    require_training_partition(rows, info['sources'], info['held_out_sha256'])
    if rows != info['records'] or signature(rows) != info['records_sha256']:
        raise ValueError('Candidate manifest changed')
    with readonly(RAW / 'database.db') as db:
        names = {n for n, in db.execute('SELECT name FROM images')}
        if names != {r['name'] for r in rows}:
            raise ValueError('Database does not contain exactly the training manifest')
        if list(db.execute('PRAGMA foreign_key_check')):
            raise ValueError('Invalid database references')
    return info, rows


def seal_inputs():
    """Bind training RGB and provenance without changing the solver manifest/DB."""
    info, rows = checked_inputs()
    if feature_fingerprint(RAW/'database.db', {r['name'] for r in rows}) != load(RAW/'preparation.complete')['feature_fingerprint']:
        raise ValueError('Training SIFT feature identities changed after preparation')
    baseline = load(BASE / 'frozen.json')['publication_audit']
    if digest(OLD / 'frames.csv') != baseline['manifest_sha256']:
        raise ValueError('Original sample manifest differs from published baseline')
    for name, sha in baseline['origin_file_sha256'].items():
        if digest(OLD / name) != sha:
            raise ValueError('Original training provenance changed: ' + name)
    old_expected = baseline['cache_input_hashes']['sampled_image_sha256']
    actual = {r['name']: digest(RAW / 'images' / r['name']) for r in rows}
    if any(actual.get(name) != sha for name, sha in old_expected.items()):
        raise ValueError('An old training JPEG differs from published baseline')
    seal = dict(inputs_sha256=digest(RAW / 'inputs.json'), frames_sha256=digest(RAW / 'frames.csv'),
                sampled_image_sha256=actual, baseline_origin_file_sha256=baseline['origin_file_sha256'],
                new_source_sha256=digest(ROOT / 'videos/route_sample6.mp4'),
                source6_extraction_sha256=digest(NEW / 'features.complete'))
    if seal['new_source_sha256'] != info['sources']['route_sample6.mp4']:
        raise ValueError('New training source changed since sampling')
    path = RAW / 'input_integrity.json'
    if path.exists() and load(path) != seal:
        raise ValueError('Sealed training inputs changed; never re-sign')
    if not path.exists():
        save_json(path, seal)
    print(f'[channel] verified training RGB/provenance: {len(actual)} JPEGs', flush=True)


def extract():
    if (NEW / 'features.complete').exists():
        info = load(NEW / 'features.complete')
        if info['source_sha256'] != digest(ROOT / 'videos/route_sample6.mp4'):
            raise ValueError('New video changed')
        return
    if NEW.exists() and any(NEW.iterdir()):
        raise FileExistsError('Incomplete extraction retained; inspect before retry')
    NEW.mkdir(parents=True)
    geometry._collect_frames([ROOT / 'videos/route_sample6.mp4'], NEW, source_id_offset=16)
    geometry._extract(NEW)
    save_json(NEW / 'features.complete', dict(source_sha256=digest(ROOT / 'videos/route_sample6.mp4'),
              frames_sha256=digest(NEW / 'frames.csv'), database_sha256=digest(NEW / 'database.db')))


def prepare():
    if (RAW / 'preparation.complete').exists():
        checked_inputs()
        seal_inputs()
        return
    fresh = load(NEW / 'features.complete')
    if fresh['database_sha256'] != digest(NEW / 'database.db'):
        raise ValueError('Extracted feature cache changed')
    baseline = load(BASE / 'frozen.json')
    provenance = baseline['publication_audit']
    if model_hashes(ANCHOR) != provenance['model_file_sha256']:
        raise ValueError('Baseline full model differs from reviewed publication')
    if digest(OLD / 'database.db') != provenance['raw_database_sha256']:
        raise ValueError('Baseline raw database differs from reviewed publication')
    old = load(OLD / 'inputs.json')
    rows = read_records(OLD / 'frames.csv') + read_records(NEW / 'frames.csv')
    sources = dict(old['sources'], **{'route_sample6.mp4': fresh['source_sha256']})
    heldout = dict(old['held_out_sha256'], **{'video8.mp4': digest(ROOT / 'videos/video8.mp4')})
    require_training_partition(rows, sources, heldout)
    if RAW.exists() and any(RAW.iterdir()):
        raise FileExistsError('Incomplete preparation retained; use a new path')
    RAW.mkdir(parents=True)
    (RAW / 'images').mkdir()
    shutil.copy2(OLD / 'database.db', RAW / 'database.db')
    new_names = [r['name'] for r in rows if r['source'] == 'route_sample6.mp4']
    with readonly(NEW / 'database.db') as src, closing(sqlite3.connect(RAW / 'database.db')) as dst, dst:
        imported = import_raw_features(src, dst, new_names)
    for r in rows:
        source = (NEW if r['source'] == 'route_sample6.mp4' else OLD) / 'images' / r['name']
        target = RAW / 'images' / r['name']
        try:
            target.hardlink_to(source)
        except OSError:
            shutil.copy2(source, target)
    for name in ('frames.csv', 'sources.csv'):
        write_records(RAW / name, rows)
    shutil.copy2(BASE / 'query_camera.json', RAW / 'query_camera.json')
    info = dict(records=rows, records_sha256=signature(rows), sources=sources,
                held_out_sources=sorted(HELDOUT), held_out_sha256=heldout,
                baseline_runtime=str(BASE), baseline_frozen_sha256=digest(BASE / 'frozen.json'),
                baseline_model_sha256=model_hashes(ANCHOR), baseline_database_sha256=digest(OLD / 'database.db'),
                baseline_matching_sha256=digest(OLD / 'matching.complete'),
                query_camera_sha256=digest(RAW / 'query_camera.json'), imported_features=imported,
                calibration_policy='Shared fixed reference prior; query prior never fitted to either held-out video',
                geometry_policy='Old poses anchor registration only; joint BA subsequently frees all poses except gauge')
    info['manifest_hash'] = signature(info)
    save_json(RAW / 'inputs.json', info)
    save_json(RAW / 'preparation.complete', dict(manifest_hash=info['manifest_hash'],
              feature_fingerprint=feature_fingerprint(RAW / 'database.db', {r['name'] for r in rows})))
    checked_inputs()
    seal_inputs()
    print(f'[channel] prepared {len(rows)} views / {len(sources)} training sources', flush=True)


def pairs():
    info, rows = checked_inputs()
    if (RAW / 'pairs.complete').exists():
        if digest(RAW / 'new_pairs.txt') != load(RAW / 'pairs.complete')['sha256']:
            raise ValueError('Candidate pairs changed')
        return
    new_indices = [i for i, r in enumerate(rows) if r['source'] == 'route_sample6.mp4']
    tuples = [(r['name'], r['frame'], r['time'], r['source'], r['source_id']) for r in rows]
    proposed = geometry._make_pairs(tuples, RAW, query_indices=new_indices[::2],
                same_source_candidates=4, cross_source_candidates=3, ensure_cross_source=True,
                sequential_steps=(1, 2, 4, 8, 16))
    lines = only_new_pairs(proposed.read_text().splitlines(), {rows[i]['name'] for i in new_indices})
    (RAW / 'new_pairs.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    save_json(RAW / 'pairs.complete', dict(sha256=digest(RAW / 'new_pairs.txt'), count=len(lines),
              manifest_hash=info['manifest_hash'], training_only_retrieval=True))


def match():
    info, rows = checked_inputs()
    if (RAW / 'matching.complete').exists():
        if digest(RAW / 'database.db') != load(RAW / 'matching.complete')['database_sha256']:
            raise ValueError('Completed matching database changed')
        return
    if digest(RAW / 'new_pairs.txt') != load(RAW / 'pairs.complete')['sha256']:
        raise ValueError('Matching pair list differs from completed proposal')
    lines = (RAW / 'new_pairs.txt').read_text().splitlines()
    for start in range(0, len(lines), 1500):
        part = RAW / f'batch-{start:05d}.txt'
        part.write_text('\n'.join(lines[start:start+1500]) + '\n', encoding='utf-8')
        geometry._match(RAW, part)
        print(f'[channel] matched {min(start+1500,len(lines))}/{len(lines)}', flush=True)
    by_name = {r['name']: r['source'] for r in rows}
    counts = Counter()
    with readonly(RAW / 'database.db') as db:
        names = {i: n for i, n in db.execute('SELECT image_id,name FROM images')}
        completed = set()
        for pid, n in db.execute('SELECT pair_id,rows FROM two_view_geometries'):
            a, b = divmod(pid, 2147483647)
            completed.add(tuple(sorted((names[a], names[b]))))
            if n >= 15 and 'route_sample6.mp4' in (by_name[names[a]], by_name[names[b]]):
                counts[' | '.join(sorted((by_name[names[a]], by_name[names[b]])))] += 1
        if any(tuple(sorted(line.split())) not in completed for line in lines):
            raise ValueError('Not every proposed pair has a verification attempt')
    save_json(RAW / 'matching.complete', dict(manifest_hash=info['manifest_hash'],
              database_sha256=digest(RAW / 'database.db'), pairs_sha256=digest(RAW / 'new_pairs.txt'),
              source_pair_counts=dict(counts), held_out_sources=sorted(HELDOUT)))


def write_model(rec, target, info, rows, **details):
    model = target / 'sparse/0'
    model.mkdir(parents=True)
    rec.write(model)
    for name in ('frames.csv', 'sources.csv'):
        shutil.copy2(RAW / name, target / name)
    result = summarize_model(rec, rows)
    result.update(manifest_hash=info['manifest_hash'], held_out_sources=sorted(HELDOUT),
                  model_sha256=model_hashes(model), **details)
    save_json(target / 'completed.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('trajectory', 'registration')}, indent=2), flush=True)
    return result


def register():
    seal_inputs()
    info, rows = checked_inputs()
    if digest(RAW / 'database.db') != load(RAW / 'matching.complete')['database_sha256']:
        raise ValueError('Unsealed matching database')
    target = WORK / 'candidates/registered_v2'
    if target.exists():
        raise FileExistsError('Registration candidate exists')
    target.mkdir(parents=True)
    rec = pc.Reconstruction(ANCHOR)
    old_poses = {i: rec.image(i).cam_from_world().matrix().copy() for i in rec.reg_image_ids()}
    old_cameras = {i: c.params.copy() for i, c in rec.cameras.items()}
    cache, database_evidence = cache_from_disposable_copy(RAW/'database.db', target/'database.db', {r['name'] for r in rows})
    rec.load(cache)
    mapper = pc.IncrementalMapper(cache)
    mapper.begin_reconstruction(rec)
    regopts = registration_options(rec.cameras)
    triopts = triangulation_options()
    targets = [rec.find_image_with_name(r['name']).image_id for r in rows if r['source'] == 'route_sample6.mp4']
    results = []
    started = time.monotonic()
    for attempt in range(2):
        pending = [i for i in targets if not rec.image(i).has_pose]
        pending.sort(key=lambda i: -mapper.observation_manager.num_visible_points3D(i))
        for n, ident in enumerate(pending):
            im = rec.image(ident)
            visible = int(mapper.observation_manager.num_visible_points3D(ident))
            ok = bool(mapper.register_next_image(regopts, ident))
            if ok:
                mapper.triangulator.triangulate_image(triopts, ident)
            results.append(dict(name=im.name, attempt=attempt, registered=ok,
                                visible_points=visible, support=int(im.num_points3D)))
            if n % 20 == 0:
                print(f'[channel] registration pass {attempt}, {n}/{len(pending)}, total={rec.num_reg_images()}', flush=True)
    # These operations use verified multiview feature correspondences; no XY snapping.
    counts = dict(completed=mapper.triangulator.complete_all_tracks(triopts),
                  merged=mapper.triangulator.merge_all_tracks(triopts))
    mapper.end_reconstruction(False)
    rec.load(cache)
    delta = max(float(np.max(np.abs(rec.image(i).cam_from_world().matrix() - p))) for i, p in old_poses.items())
    if delta > 1e-8:
        raise ValueError('Registration moved a fixed baseline camera')
    if set(rec.cameras) != set(old_cameras) or any(not np.array_equal(rec.camera(i).params, p) for i, p in old_cameras.items()):
        raise ValueError('Registration changed fixed reference intrinsics')
    filtered = filter_geometry(rec, .01)
    rec.update_point_3d_errors()
    write_model(rec, target, info, rows, phase='registered_and_triangulated', registration=results,
                triangulation=counts, filtered=filtered, elapsed_s=time.monotonic()-started,
                maximum_old_camera_matrix_change=delta, baseline_model_sha256=info['baseline_model_sha256'],
                native_database_copy=database_evidence,
                training_database_sha256=digest(RAW/'database.db'), matching_complete_sha256=digest(RAW/'matching.complete'))


def refine(seconds=300., iterations=35):
    info, rows = checked_inputs()
    source, target = WORK / 'candidates/registered_v2', WORK / 'candidates/joint'
    if target.exists():
        raise FileExistsError('Refined candidate exists')
    previous = load(source / 'completed.json')
    if (previous['manifest_hash'] != info['manifest_hash']
            or previous['training_database_sha256'] != load(RAW/'matching.complete')['database_sha256']
            or previous['matching_complete_sha256'] != digest(RAW/'matching.complete')):
        raise ValueError('Registration checkpoint belongs to a different training/matching identity')
    if model_hashes(source / 'sparse/0') != previous['model_sha256']:
        raise ValueError('Registration checkpoint changed')
    rec = pc.Reconstruction(source / 'sparse/0')
    before = {i: rec.image(i).projection_center().copy() for i in rec.reg_image_ids()}
    before_cameras = {i: c.params.copy() for i, c in rec.cameras.items()}
    opts = pcg_options(phase='joint', seconds=seconds, iterations=iterations, threads=4)
    cfg = pc.BundleAdjustmentConfig()
    for ident in rec.reg_image_ids():
        cfg.add_image(ident)
    cfg.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    before_error = rec.compute_mean_reprojection_error()
    filtered_before = filter_geometry(rec, .01, include_reprojection=False)
    started = time.monotonic()
    print(f'[channel] free-pose PCG BA: {rec.num_reg_images()} views, {rec.num_points3D()} landmarks', flush=True)
    adjuster = pc.create_default_bundle_adjuster(opts, cfg, rec)
    summary = adjuster.solve()
    solver = dict(usable=summary.is_solution_usable(), termination=str(summary.termination_type), report=summary.summary())
    del adjuster
    filtered_after = filter_geometry(rec, .01)
    rec.update_point_3d_errors()
    if set(rec.cameras) != set(before_cameras) or any(not np.array_equal(rec.camera(i).params, p) for i, p in before_cameras.items()):
        raise ValueError('Joint BA changed fixed reference intrinsics')
    if set(rec.reg_image_ids()) != set(before):
        raise ValueError('Joint BA/filtering changed registered camera membership')
    old_names = {r['name'] for r in rows if r['source'] != 'route_sample6.mp4'}
    moves = [float(np.linalg.norm(rec.image(i).projection_center()-p)) for i, p in before.items() if rec.image(i).name in old_names]
    report = write_model(rec, target, info, rows, phase='joint_bundle_adjusted',
                solver=solver, input_model_sha256=previous['model_sha256'], elapsed_s=time.monotonic()-started,
                input_reprojection_px=before_error, filtered_before=filtered_before, filtered_after=filtered_after,
                old_camera_displacement_p50_p95_max=np.percentile(moves, [50,95,100]).tolist(),
                registered_and_triangulated_provenance_sha256=digest(source / 'completed.json'),
                training_database_sha256=previous['training_database_sha256'],
                matching_complete_sha256=previous['matching_complete_sha256'],
                all_poses_free_except_gauge=True, focal_length_fixed=True)
    if not solver['usable'] or not report['numerically_valid']:
        raise ValueError('Joint candidate failed solver/numerical usability; diagnostics retained')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('extract', 'prepare', 'seal_inputs', 'pairs', 'match', 'register', 'refine'))
    parser.add_argument('--seconds', type=float, default=300.)
    parser.add_argument('--iterations', type=int, default=35)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    pc.logging.minloglevel = int(pc.logging.WARNING)
    if args.stage == 'refine':
        refine(args.seconds, args.iterations)
    else:
        globals()[args.stage]()


if __name__ == '__main__':
    main()
