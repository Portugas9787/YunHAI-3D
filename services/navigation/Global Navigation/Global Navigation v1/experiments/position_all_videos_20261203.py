"""Checkpoint global positioning, without running BA or retriangulation.

Use --prepare-only on Windows to copy an already verified standalone snapshot;
then --run-only on Linux to avoid the Windows std-hash track-building slowdown.
--fresh-snapshot explicitly takes a new SQLite backup from the frozen raw stage
instead, when a previous snapshot no longer matches its recorded hash.
The output marker is positioning.json, deliberately never solve.json.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path, PureWindowsPath
import shutil
import sys
import time

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
sys.path.insert(0, str(ROOT/'app'))
from reinitialize_all_videos_20261203 import STAGE, CANDIDATES, validate_input, options_for
from build_all_videos_20261203 import SOURCE_ORDER, digest, read_rows, readonly, writable, save_json
from builder.trajectory_quality import trajectory_diagnostics

ARTIFACTS = ('inputs.json', 'frames.csv', 'sources.csv', 'matching.complete', 'database.db')
DEFAULT_OUTPUT = CANDIDATES/'global_positioning_only'
DEFAULT_SNAPSHOT = CANDIDATES/'global_reinitialized_linux_fixed_k'


def artifact_hashes_by_name(provenance):
    hashes = {}
    for path, sha in provenance['source_file_sha256'].items():
        name = PureWindowsPath(path).name
        if name in hashes:
            raise ValueError('Duplicate source artifact name in provenance')
        hashes[name] = sha
    if set(hashes) != set(ARTIFACTS):
        raise ValueError('Provenance does not cover the complete frozen source stage')
    return hashes


def require_no_sqlite_sidecar(database):
    for suffix in ('-wal', '-journal'):
        sidecar = Path(str(database)+suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError(f'Nonempty SQLite sidecar; refusing an unsafe file copy: {sidecar}')


def verify_raw_sources(stage, provenance):
    stage = Path(stage)
    hashes = artifact_hashes_by_name(provenance)
    for name, sha in hashes.items():
        if not (stage/name).is_file() or digest(stage/name) != sha:
            raise ValueError(f'Frozen source artifact changed: {name}')
    manifest = json.loads((stage/'inputs.json').read_text(encoding='utf-8'))
    if not manifest.get('manifest_hash') or manifest['manifest_hash'] != provenance.get('manifest_hash'):
        raise ValueError('Snapshot provenance and source manifest disagree')
    return hashes


def verify_reusable_snapshot(candidate, stage, *, require_snapshot=True):
    candidate = Path(candidate)
    provenance = json.loads((candidate/'provenance.json').read_text(encoding='utf-8'))
    verify_raw_sources(stage, provenance)
    if require_snapshot:
        database = candidate/'database.db'
        require_no_sqlite_sidecar(database)
        if not database.is_file() or digest(database) != provenance.get('snapshot_database_sha256_before_solve'):
            raise ValueError('Reusable snapshot hash changed; use --fresh-snapshot for a new raw-stage backup')
    return provenance


def positioning_options(names, track_cap=200000):
    opts = options_for(names, track_cap=track_cap)
    opts.mapper.skip_bundle_adjustment = True
    opts.mapper.skip_retriangulation = True
    return opts


def prepare(stage, prior, output, *, fresh_snapshot=False, track_cap=200000):
    stage, prior, output = (Path(p).resolve() for p in (stage, prior, output))
    if any(output.is_relative_to(p) or p.is_relative_to(output) for p in (stage, prior)):
        raise ValueError('Output must be independent of both input directories')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output already exists; use --run-only for an already prepared candidate')
    print('[prepare] Validating all source rows and frozen input hashes', flush=True)
    records, manifest, matching, stats = validate_input(stage)
    if len(records) != 5197:
        raise ValueError('This experiment requires all 5197 sampled rows')
    positioning_options([r['name'] for r in records], track_cap)
    provenance = verify_reusable_snapshot(prior, stage, require_snapshot=not fresh_snapshot)
    output.mkdir(parents=True)
    temporary = output/'database.copying.db'
    if fresh_snapshot:
        print('[prepare] Taking a new native SQLite backup from the frozen raw stage', flush=True)
        with readonly(stage/'database.db') as source, writable(temporary) as destination:
            source.backup(destination)
    else:
        print('[prepare] Copying the verified standalone database as a whole file', flush=True)
        shutil.copyfile(prior/'database.db', temporary)
        if digest(temporary) != provenance['snapshot_database_sha256_before_solve']:
            raise ValueError('Copied snapshot hash disagrees with source provenance')
    database = output/'database.db'
    temporary.replace(database)
    verify_raw_sources(stage, provenance)
    with readonly(database) as db:
        names = {name for (name,) in db.execute('SELECT name FROM images')}
        if names != {r['name'] for r in records}:
            raise ValueError('Copied database does not contain the complete manifest')
        if db.execute('SELECT COUNT(*) FROM two_view_geometries').fetchone()[0] != stats['two_view_geometries']:
            raise ValueError('Copied database has different verified pairs')
    for name in ARTIFACTS[:-1]:
        shutil.copy2(stage/name, output/name)
    prepared = dict(manifest_hash=manifest['manifest_hash'], sampled=len(records), source_count=17,
                    source_file_sha256=provenance['source_file_sha256'],
                    snapshot_database_sha256_before_solve=digest(database),
                    source_database_stats=stats, matching_completion=matching,
                    prior_provenance_sha256=digest(prior/'provenance.json'),
                    prior_snapshot=str(prior), fresh_snapshot=bool(fresh_snapshot),
                    prepared_artifact_sha256={name:digest(output/name) for name in ARTIFACTS[:-1]},
                    track_cap=track_cap, phase='prepared', runtime_published=False)
    save_json(output/'prepared.json', prepared)
    print(f'[prepare] Complete: {output}; run this candidate on Linux with --run-only', flush=True)


def summarize_model(rec, records):
    training, per_source = [], {}
    for source in dict.fromkeys(r['source'] for r in records):
        rows = [r for r in records if r['source'] == source]
        tuples = [(r['name'],int(r['frame']),float(r['time']),source,int(r['source_id'])) for r in rows]
        count = sum((im:=rec.find_image_with_name(r['name'])) is not None and im.has_pose for r in rows)
        training.append(dict(file=source, sampled=len(rows), registered=count))
        try:
            per_source[source] = trajectory_diagnostics(rec, tuples)
        except ValueError as error:
            per_source[source] = dict(registered=count, usable_continuity=False, reason=str(error))
    error = float(rec.compute_mean_reprojection_error())
    finite_poses = all(np.isfinite(im.projection_center()).all() for im in rec.images.values() if im.has_pose)
    return dict(training_sources=training, registered=rec.num_reg_images(), landmarks=rec.num_points3D(),
                mean_reprojection_px=error if math.isfinite(error) else None,
                numerically_valid=finite_poses and math.isfinite(error) and 0 <= error < 1e6,
                trajectory=dict(per_source=per_source,
                    severe_jump_count=sum(q.get('severe_jump_count',0) for q in per_source.values()),
                    usable_continuity=all(q['usable_continuity'] for q in per_source.values()),
                    limitation='Internal continuity only; no metric truth, held-out accuracy, or traversability proof'))


def run_positioning(stage, output):
    stage, output = Path(stage).resolve(), Path(output).resolve()
    if sys.platform == 'win32' and getattr(pc,'__hash_map_backend__','std') == 'std':
        raise ValueError('Run GP on Linux; Windows std hashing is unsuitable here. Use --prepare-only on Windows.')
    prepared = json.loads((output/'prepared.json').read_text(encoding='utf-8'))
    if (output/'positioning.json').exists() or (output/'global').exists():
        raise ValueError('Candidate has already started or completed; refusing to overwrite its model')
    print('[positioning] Verifying prepared snapshot and original frozen inputs', flush=True)
    verify_raw_sources(stage, prepared)
    for name, sha in prepared['prepared_artifact_sha256'].items():
        if digest(output/name) != sha:
            raise ValueError(f'Prepared manifest changed: {name}')
    database = output/'database.db'
    require_no_sqlite_sidecar(database)
    if digest(database) != prepared['snapshot_database_sha256_before_solve']:
        raise ValueError('Prepared snapshot hash changed')
    records = read_rows(output/'frames.csv')
    if len(records)!=5197 or {r['source'] for r in records}!=set(SOURCE_ORDER):
        raise ValueError('Prepared manifest is not the full 17-source experiment')
    opts = positioning_options([r['name'] for r in records], prepared['track_cap'])
    save_json(output/'provenance.json', dict(prepared, phase='global_positioning_only',
              pycolmap_version=pc.__version__, build=str(pc.COLMAP_build),
              skip_bundle_adjustment=True, skip_retriangulation=True,
              shared_calibration_verified=False, view_graph_calibration_called=False,
              gp_max_iterations=100, gp_has_practical_wall_timeout=False,
              runtime_published=False))
    native_output = output/'global'
    native_output.mkdir()
    print('[positioning] Starting full-graph GP only; BA and retriangulation are disabled', flush=True)
    started = time.monotonic()
    models = pc.global_mapping(database, stage/'images', native_output, options=opts)
    elapsed = time.monotonic()-started
    if not models:
        raise RuntimeError('Global positioning returned no model')
    rec = max(models.values(), key=lambda model:model.num_reg_images())
    if rec.num_reg_images()<3 or rec.num_points3D()==0 or rec.num_cameras()!=1:
        raise ValueError('Global positioning returned an empty or unexpected model')
    expected_k = prepared['source_database_stats']['intrinsics']
    if not np.allclose(next(iter(rec.cameras.values())).params,expected_k,rtol=0,atol=1e-7):
        raise ValueError('Fixed-K positioning unexpectedly changed intrinsics')
    rec.update_point_3d_errors()
    final = output/'sparse/0'
    final.mkdir(parents=True)
    rec.write(final)
    report = summarize_model(rec, records)
    report.update(manifest_hash=prepared['manifest_hash'],phase='positioning_complete',
                  elapsed_s=elapsed,model_count=len(models),
                  model_sha256={p.name:digest(p) for p in final.glob('*.bin')},
                  source_file_sha256=prepared['source_file_sha256'],
                  frames_sha256=digest(output/'frames.csv'),sources_sha256=digest(output/'sources.csv'),
                  intrinsics=next(iter(rec.cameras.values())).params.tolist(),
                  bundle_adjustment_done=False,retriangulation_done=False,
                  coordinate_frame='New monocular gauge; no old vertical frame copied',
                  navigation_accepted=False,runtime_published=False)
    verify_raw_sources(stage, prepared)
    save_json(output/'positioning.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('trajectory','source_file_sha256')},indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=STAGE)
    parser.add_argument('--snapshot-from',type=Path,default=DEFAULT_SNAPSHOT)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--fresh-snapshot',action='store_true')
    parser.add_argument('--track-cap',type=int,default=200000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only',action='store_true')
    mode.add_argument('--run-only',action='store_true')
    args = parser.parse_args()
    if not args.run_only:
        prepare(args.input,args.snapshot_from,args.output,fresh_snapshot=args.fresh_snapshot,track_cap=args.track_cap)
    if not args.prepare_only:
        run_positioning(args.input,args.output)


if __name__=='__main__':
    main()
