"""Prepare a training-only video7 holdout experiment; never load an SfM model.

copy: retain per-image features/JPEGs and training-training raw 2D matches only.
pairs: recompute IDF/retrieval on training images and list pending verification.
match: explicitly run the existing pair matcher; mark complete only after every
candidate has an attempted two-view verification. No GP/BA/runtime publication.

Historical two-view geometry has mixed provenance, so none is trusted/imported.
The fixed camera comes from the declared pre-video7 calibration artifact only.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
from contextlib import closing
import csv
import inspect
import json
from pathlib import Path
import shutil
import sqlite3
import struct
import sys

import cv2
import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from builder import multi_geometry as geometry
from build_all_videos_20261203 import digest, signature, save_json, feature_fingerprint, readonly

DEFAULT_INPUT = ROOT / '.cache/all_videos_20261203/reconstruction'
DEFAULT_OUTPUT = ROOT / '.cache/holdout_video7_20261204/reconstruction'
DEFAULT_CALIBRATION = ROOT.parents[4] / 'maps/all_recordings_tv_pillar/sparse/0/cameras.bin'
PAIR_BASE = 2147483647
PAIR_OPTIONS = dict(query_stride=2, same_source_candidates=3, cross_source_candidates=2,
                    ensure_cross_source=True, sequential_steps=(1, 2, 4, 8, 16))


def normalized(records):
    rows = [dict(name=r['name'], frame=int(r['frame']), time=float(r['time']),
                 source=r['source'], source_id=int(r['source_id'])) for r in records]
    if len({r['name'] for r in rows}) != len(rows):
        raise ValueError('Manifest needs unique image names')
    source_ids = {}
    for r in rows:
        if (Path(r['name']).name != r['name'] or not r['source'] or r['frame'] < 0
                or not np.isfinite(r['time']) or r['time'] < 0):
            raise ValueError('Invalid manifest row')
        if source_ids.setdefault(r['source'], r['source_id']) != r['source_id']:
            raise ValueError('Source ID is inconsistent')
    if len(set(source_ids.values())) != len(source_ids):
        raise ValueError('Source IDs must be one-to-one')
    for name in source_ids:
        times = [r['time'] for r in rows if r['source'] == name]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError('Source timestamps must increase')
    return rows


def read_records(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return normalized(list(csv.DictReader(f)))


def write_records(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['name', 'frame', 'time', 'source', 'source_id'])
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def camera_prior(path, training_hashes, heldout_hash):
    path = Path(path).resolve()
    manifest = path.parents[2] / 'frozen.json'
    provenance = load(manifest)
    sources = provenance.get('training_sources', [])
    if (not sources or any(not s.get('sha256') or s['sha256'] == heldout_hash
                           or s['sha256'] not in set(training_hashes.values()) for s in sources)):
        raise ValueError('Calibration must have declared training-only provenance, excluding held-out data')
    data = path.read_bytes()
    if len(data) != 56:
        raise ValueError('Expected one pre-video7 SIMPLE_PINHOLE camera')
    count, ident, model, width, height, f, cx, cy = struct.unpack('<QIiQQddd', data)
    if (count, ident, model, width, height) != (1, 1, 0, 960, 540) or not np.isfinite([f, cx, cy]).all() or f <= 0:
        raise ValueError('Unexpected pre-video7 calibration format')
    return dict(camera_id=1, model=0, width=width, height=height, params=[f, cx, cy], prior_focal_length=True,
                file=str(path), sha256=digest(path), declared_sources=sources,
                provenance_file=str(manifest), provenance_sha256=digest(manifest),
                scope='Declared pre-video7 calibration artifact only; no pose/XYZ import or physical calibration claim')


def verification_policy():
    # Keep these settings bound to the actual reused implementation.
    return dict(pycolmap_version=pc.__version__, function_sha256=signature(inspect.getsource(geometry._match)),
                ransac_max_error_px=3., ransac_max_num_trials=1800, ransac_seed=13,
                cpu_threads=min(6, os.cpu_count() or 1), gpu=False, pairing_block_size=128,
                historical_two_view_geometries_reused=False)


def checked_blob(row, feature_counts=None):
    ident, n, columns, blob = row
    if columns != 2 or n < 0 or (0 if blob is None else len(blob)) != n * 8:
        raise ValueError('Invalid raw match array')
    if n and feature_counts is not None:
        a, b = divmod(ident, PAIR_BASE)
        matches = np.frombuffer(blob, np.uint32).reshape(n, columns)
        if np.max(matches[:, 0]) >= feature_counts[a] or np.max(matches[:, 1]) >= feature_counts[b]:
            raise ValueError('Raw match feature index is out of bounds')


def prepare(source, output, heldout, calibration, *, expected_rows=4884, expected_sources=16):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Training stage must be independent of its source')
    for suffix in ('-wal', '-journal'):
        sidecar = Path(str(source / 'database.db') + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError('Source database has an active sidecar; wait for writers')
    original = load(source / 'inputs.json')
    rows = read_records(source / 'frames.csv')
    if rows != normalized(original['records']) or rows != read_records(source / 'sources.csv'):
        raise ValueError('Raw source manifest disagreement')
    if load(source / 'matching.complete').get('manifest_hash') != original['manifest_hash']:
        raise ValueError('Raw stage matching marker disagrees with its manifest')
    hashes = original['sources']
    if heldout not in hashes or {r['source'] for r in rows} != set(hashes):
        raise ValueError('Held-out source or source hashes missing')
    if len(set(hashes.values())) != len(hashes):
        raise ValueError('Duplicate source SHA aliases need explicit exclusion before preparing a holdout')
    train_hashes = {n: h for n, h in hashes.items() if n != heldout}
    order = [s for s in dict.fromkeys(r['source'] for r in rows) if s != heldout]
    kept = [{**r, 'source_id': order.index(r['source'])} for r in rows if r['source'] != heldout]
    if len(kept) != expected_rows or len(order) != expected_sources:
        raise ValueError(f'Expected {expected_rows} samples / {expected_sources} training sources')
    prior = camera_prior(calibration, train_hashes, hashes[heldout])
    identity = dict(records=kept, sources=train_hashes, held_out_sources=[heldout],
                    held_out_sha256={heldout: hashes[heldout]}, calibration=prior)
    identity_hash = signature(identity)
    if (output / 'preparation.complete').is_file():
        result = validate_prepared(output)
        if result['manifest_hash'] != identity_hash:
            raise ValueError('Existing holdout stage has different manifest/calibration identity')
        if digest(source / 'database.db') != result['source_database_sha256']:
            raise ValueError('Original raw database changed since preparation')
        return result
    if output.exists() and any(output.iterdir()):
        raise ValueError('Incomplete output is preserved; use a new empty stage')
    source_hash = digest(source / 'database.db')
    output.mkdir(parents=True)
    (output / 'images').mkdir()
    needed = {r['name'] for r in kept}
    feature_counts, image_hashes = {}, {}
    with pc.Database.open(output / 'database.db'):
        pass
    with readonly(source / 'database.db') as src, closing(sqlite3.connect(output / 'database.db')) as dst, dst:
        source_images = list(src.execute('SELECT image_id,name,camera_id FROM images'))
        if {r[1] for r in source_images} != {r['name'] for r in rows}:
            raise ValueError('Raw database images disagree with the full manifest')
        selected = [r for r in source_images if r[1] in needed]
        dst.execute('INSERT INTO cameras VALUES(1,0,960,540,?,1)', (np.array(prior['params'], np.float64).tobytes(),))
        dst.execute('INSERT INTO rigs VALUES(1,1,0)')
        for ident, name, source_camera in selected:
            k = src.execute('SELECT * FROM keypoints WHERE image_id=?', (ident,)).fetchone()
            d = src.execute('SELECT * FROM descriptors WHERE image_id=?', (ident,)).fetchone()
            if k is None or d is None or k[1] != d[2] or k[2] < 2:
                raise ValueError(f'Incomplete raw features for {name}')
            if len(k[3] or b'') != k[1] * k[2] * 4 or len(d[4] or b'') != d[2] * d[3]:
                raise ValueError(f'Invalid raw feature bytes for {name}')
            dst.execute('INSERT INTO images VALUES(?,?,1)', (ident, name))
            dst.execute('INSERT INTO keypoints VALUES(?,?,?,?)', k)
            dst.execute('INSERT INTO descriptors VALUES(?,?,?,?,?)', d)
            # New trivial frame membership only: no inherited priors, rig
            # extrinsics, camera poses, tracks, or point coordinates exist here.
            dst.execute('INSERT INTO frames VALUES(?,1)', (ident,))
            dst.execute('INSERT INTO frame_data VALUES(?,?,1,0)', (ident, ident))
            feature_counts[ident] = k[1]
            src_image, target = source / 'images' / name, output / 'images' / name
            image_hashes[name] = digest(src_image)
            try:
                os.link(src_image, target)
            except OSError:
                shutil.copyfile(src_image, target)
        copied_pairs = 0
        for pid, n, columns in src.execute('SELECT pair_id,rows,cols FROM matches'):
            a, b = divmod(pid, PAIR_BASE)
            if a not in feature_counts or b not in feature_counts:
                continue
            row = src.execute('SELECT * FROM matches WHERE pair_id=?', (pid,)).fetchone()
            checked_blob(row, feature_counts)
            dst.execute('INSERT INTO matches VALUES(?,?,?,?)', row)
            copied_pairs += 1
        if list(dst.execute('PRAGMA foreign_key_check')):
            raise ValueError('Training database has invalid references')
    if digest(source / 'database.db') != source_hash:
        raise ValueError('Source database changed while preparing; output is incomplete')
    manifest = dict(version=1, **identity, manifest_hash=identity_hash,
                    training_sources=[dict(file=s, sha256=train_hashes[s], sampled=sum(r['source'] == s for r in kept)) for s in order],
                    held_out_sample_names=[r['name'] for r in rows if r['source'] == heldout],
                    initialized_from_existing_model=False, inherited_xyz=False, inherited_camera_poses=False,
                    source_stage=str(source), source_manifest_hash=original['manifest_hash'],
                    source_inputs_sha256=digest(source / 'inputs.json'), source_database_sha256=source_hash,
                    raw_matches_reused=copied_pairs, historical_two_view_geometries_reused=0,
                    verification_policy=verification_policy(), navigation_accepted=False, runtime_published=False)
    save_json(output / 'inputs.json', manifest)
    write_records(output / 'frames.csv', kept)
    write_records(output / 'sources.csv', kept)
    save_json(output / 'image_hashes.json', image_hashes)
    result = dict(manifest_hash=identity_hash, source_database_sha256=source_hash,
                  sampled=len(kept), source_count=len(order), held_out_sources=[heldout],
                  inputs_sha256=digest(output / 'inputs.json'), frames_sha256=digest(output / 'frames.csv'),
                  sources_sha256=digest(output / 'sources.csv'), image_hashes_sha256=digest(output / 'image_hashes.json'),
                  feature_fingerprint=feature_fingerprint(output / 'database.db', needed),
                  raw_matches_reused=copied_pairs, geometry_reverification_required=True)
    save_json(output / 'preparation.complete', result)
    validate_prepared(output)
    print(f'[holdout] Prepared {len(kept)} training samples; reused {copied_pairs} raw 2D match arrays; no poses/XYZ', flush=True)
    return result


def validate_prepared(stage):
    stage = Path(stage)
    mark, inputs = load(stage / 'preparation.complete'), load(stage / 'inputs.json')
    for filename, key in [('inputs.json', 'inputs_sha256'), ('frames.csv', 'frames_sha256'),
                          ('sources.csv', 'sources_sha256'), ('image_hashes.json', 'image_hashes_sha256')]:
        if digest(stage / filename) != mark[key]:
            raise ValueError('Preparation manifest/hash changed: ' + filename)
    records = read_records(stage / 'frames.csv')
    names = {r['name'] for r in records}
    if (records != normalized(inputs['records']) or names & set(inputs['held_out_sample_names'])
            or any(r['source'] in inputs['held_out_sources'] for r in records)):
        raise ValueError('Training and held-out source isolation failed')
    if any(stage.glob('**/*.bin')) or any((stage / name).exists() for name in ('anchor', 'sparse')):
        raise ValueError('Prepared raw stage must contain no inherited binary model, poses or XYZ')
    if {p.name for p in (stage / 'images').iterdir()} != names:
        raise ValueError('Training JPEG inventory differs from the manifest')
    for name, sha in load(stage / 'image_hashes.json').items():
        if digest(stage / 'images' / name) != sha:
            raise ValueError('Training JPEG hash changed: ' + name)
    if feature_fingerprint(stage / 'database.db', names) != mark['feature_fingerprint']:
        raise ValueError('Training features fingerprint changed')
    with readonly(stage / 'database.db') as db:
        ids = {i for (i,) in db.execute('SELECT image_id FROM images')}
        for table in ('matches', 'two_view_geometries'):
            for (pid,) in db.execute('SELECT pair_id FROM ' + table):
                a, b = divmod(pid, PAIR_BASE)
                if a not in ids or b not in ids:
                    raise ValueError('A pair references data outside the training split')
        if db.execute('SELECT COUNT(*) FROM pose_priors').fetchone()[0] or db.execute('SELECT COUNT(*) FROM rig_sensors').fetchone()[0]:
            raise ValueError('Inherited pose/rig priors are forbidden')
        if list(db.execute('PRAGMA foreign_key_check')):
            raise ValueError('Training database references are invalid')
    return mark


def pair_ids(stage, path):
    inputs = load(Path(stage) / 'inputs.json')
    with readonly(Path(stage) / 'database.db') as db:
        ids = {n: i for i, n in db.execute('SELECT image_id,name FROM images')}
    result = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) != 2 or any(n not in ids for n in parts) or parts[0] == parts[1]:
            raise ValueError('Candidate pair contains a non-training/invalid image')
        a, b = (ids[n] for n in parts)
        pid = min(a, b) * PAIR_BASE + max(a, b)
        if pid in result:
            raise ValueError('Duplicate candidate pair')
        result[pid] = line
    return result


def validate_pairs(stage):
    stage = Path(stage)
    mark = load(stage / 'pairs.complete')
    if mark.get('mode') is not None:
        from augment_holdout_pairs_20261204 import validate_augmentation_pairs
        return validate_augmentation_pairs(stage, mark)
    if (mark['manifest_hash'] != load(stage / 'inputs.json')['manifest_hash']
            or mark['candidate_sha256'] != digest(stage / 'candidate_pairs.txt')
            or mark['retrieval_function_sha256'] != signature(inspect.getsource(geometry._make_pairs))
            or signature(mark['pair_options']) != signature(PAIR_OPTIONS)):
        raise ValueError('Candidate pair hash/implementation/options changed')
    pairs = pair_ids(stage, stage / 'candidate_pairs.txt')
    if len(pairs) != mark['candidate_count']:
        raise ValueError('Candidate count changed')
    return pairs


def matching_request(stage):
    stage = Path(stage)
    inputs = load(stage / 'inputs.json')
    request = dict(manifest_hash=inputs['manifest_hash'], candidate_sha256=digest(stage/'candidate_pairs.txt'),
                   verification_policy=verification_policy(), camera_prior=inputs['calibration'])
    pairs = load(stage/'pairs.complete')
    if pairs.get('mode') is not None:
        request['augmentation_sha256'] = pairs['augmentation_sha256']
    return request


def pending_pairs(stage):
    stage = Path(stage)
    pairs = validate_pairs(stage)
    with readonly(stage / 'database.db') as db:
        verified = {p for (p,) in db.execute('SELECT pair_id FROM two_view_geometries')}
        if verified - set(pairs):
            raise ValueError('Non-candidate two-view geometry would bypass training-only retrieval')
    pending = [line for p, line in pairs.items() if p not in verified]
    (stage / 'pending_pairs.txt').write_text(''.join(line + '\n' for line in pending), encoding='utf-8')
    return pending


def prepare_pairs(stage):
    stage = Path(stage)
    mark = validate_prepared(stage)
    if not (stage / 'pairs.complete').exists():
        records = read_records(stage / 'frames.csv')
        tuples = [(r['name'], r['frame'], r['time'], r['source'], r['source_id']) for r in records]
        geometry._make_pairs(tuples, stage, **PAIR_OPTIONS)
        pairs = pair_ids(stage, stage / 'candidate_pairs.txt')
        save_json(stage / 'pairs.complete', dict(manifest_hash=mark['manifest_hash'],
                  candidate_count=len(pairs), candidate_sha256=digest(stage / 'candidate_pairs.txt'),
                  retrieval_function_sha256=signature(inspect.getsource(geometry._make_pairs)),
                  pair_options=PAIR_OPTIONS, idf_fit_sources='training_only',
                  sampled=len(records), held_out_sources=mark['held_out_sources']))
    pending = pending_pairs(stage)
    print(f'[holdout] Training-only candidates ready; {len(pending)} pairs await matching/verification', flush=True)
    return len(pending)


def write_matching_complete(stage):
    stage = Path(stage)
    mark = validate_prepared(stage)
    pending = pending_pairs(stage)
    if pending:
        raise ValueError(f'{len(pending)} pending pairs lack attempted two-view verification coverage')
    request = load(stage / 'matching.request.json')
    if request != matching_request(stage):
        raise ValueError('Matching invocation policy/provenance differs')
    with readonly(stage / 'database.db') as db:
        counts = {str(config): count for config, count in db.execute(
            'SELECT config,COUNT(*) FROM two_view_geometries GROUP BY config')}
        usable = db.execute('SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15').fetchone()[0]
    complete = dict(manifest_hash=mark['manifest_hash'], candidate_sha256=digest(stage / 'candidate_pairs.txt'),
                    candidate_pairs=len(validate_pairs(stage)), usable_verified_pairs=usable,
                    config_counts=counts, verification_policy=verification_policy(),
                    feature_fingerprint=mark['feature_fingerprint'], database_sha256=digest(stage / 'database.db'),
                    held_out_sources=mark['held_out_sources'], initialized_from_existing_model=False)
    if 'augmentation_sha256' in request:
        from augment_holdout_pairs_20261204 import augmentation_completion_fields
        complete.update(augmentation_completion_fields(stage))
    completed_path = stage / 'matching.complete'
    if completed_path.exists():
        existing = load(completed_path)
        if existing != complete:
            raise ValueError('Completed matching database/hash/provenance changed; refusing to re-sign it')
        return existing
    save_json(completed_path, complete)
    return complete


def match(stage):
    stage = Path(stage)
    prepare_pairs(stage)
    if (stage / 'matching.complete').exists():
        return write_matching_complete(stage)
    inputs = load(stage / 'inputs.json')
    request = matching_request(stage)
    path = stage / 'matching.request.json'
    if path.exists() and load(path) != request:
        raise ValueError('Resume matching settings/calibration changed')
    if not path.exists():
        with readonly(stage / 'database.db') as db:
            if db.execute('SELECT COUNT(*) FROM two_view_geometries').fetchone()[0]:
                raise ValueError('Unattributed geometry exists before the controlled matching invocation')
        save_json(path, request)
    if pending_pairs(stage):
        geometry._match(stage, stage / 'pending_pairs.txt')
    result = write_matching_complete(stage)
    print(f'[holdout] Matching complete: {result["candidate_pairs"]} attempted, {result["usable_verified_pairs"]} usable', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--held-out', default='video7.mp4')
    parser.add_argument('--calibration', type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument('--through', choices=('copy', 'pairs', 'match'), default='copy')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT / '.cache').resolve()):
        raise ValueError('CLI output must be an isolated stage inside this project .cache')
    cv2.setNumThreads(1)
    prepare(args.input, args.output, args.held_out, args.calibration)
    if args.through in ('pairs', 'match'):
        prepare_pairs(args.output)
    if args.through == 'match':
        match(args.output)


if __name__ == '__main__':
    main()
