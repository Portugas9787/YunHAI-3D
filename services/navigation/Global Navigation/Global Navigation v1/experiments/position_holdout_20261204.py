"""Fresh video7-excluded global positioning, without hidden BA or old poses.

Prepare a verified SQLite snapshot on Windows, then run GP only in Linux.
The source stage must have completed training-only matching. It is never
subsetted from an existing 3D model. All training samples remain in manifests.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pycolmap as pc

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from position_all_videos_20261203 import (ARTIFACTS,SOURCE_ORDER,digest,read_rows,save_json,
    positioning_options,verify_raw_sources,require_no_sqlite_sidecar,summarize_model)
from build_all_videos_20261203 import readonly,writable
from prepare_holdout_20261204 import validate_prepared,validate_pairs,verification_policy

TRAINING=[s for s in SOURCE_ORDER if s!='video7.mp4']
STAGE=ROOT/'.cache/holdout_video7_20261204/reconstruction'
OUTPUT=STAGE.parent/'candidates/positioning'

def require_training_origin(report):
    if report.get('held_out_sources')!=['video7.mp4'] or report.get('initialized_from_existing_model') is not False:
        raise ValueError('Require explicit video7 exclusion and no existing-model initialization')

def training_options(names):
    if not names or any(Path(name).name.startswith('s7_') for name in names):
        raise ValueError('Held-out query image cannot enter the global positioning solver')
    opts=positioning_options(names)
    opts.num_threads=opts.mapper.num_threads=4
    return opts

def validate_input(stage):
    stage=Path(stage)
    manifest=json.loads((stage/'inputs.json').read_text(encoding='utf-8'))
    require_training_origin(manifest)
    complete=json.loads((stage/'matching.complete').read_text(encoding='utf-8'))
    if not manifest.get('manifest_hash') or complete.get('manifest_hash')!=manifest['manifest_hash']:
        raise ValueError('Training matching is incomplete or belongs to another partition')
    if complete.get('database_sha256')!=digest(stage/'database.db'):
        raise ValueError('Completed training matching database changed')
    prepared=validate_prepared(stage)
    candidate_pairs=validate_pairs(stage)
    if (complete.get('candidate_sha256')!=digest(stage/'candidate_pairs.txt')
            or complete.get('candidate_pairs')!=len(candidate_pairs)
            or complete.get('feature_fingerprint')!=prepared['feature_fingerprint']
            or complete.get('verification_policy')!=verification_policy()
            or complete.get('held_out_sources')!=['video7.mp4']):
        raise ValueError('Matching completion is not bound to the verified training preparation')
    records=read_rows(stage/'frames.csv')
    names={r['name'] for r in records}
    if len(records)!=4884 or len(names)!=4884 or {r['source'] for r in records}!=set(TRAINING):
        raise ValueError('Expected all 4884 training rows from the declared16 sources')
    training_options(sorted(names))
    for source in TRAINING:
        rows=[r for r in records if r['source']==source]
        stamps=sorted(float(r['time']) for r in rows)
        if not np.isfinite(stamps).all() or any(b<=a for a,b in zip(stamps,stamps[1:])):
            raise ValueError('Nonfinite/duplicate training timestamp')
    if any(not (stage/'images'/name).is_file() for name in names):
        raise ValueError('A declared training JPEG is missing')
    with readonly(stage/'database.db') as db:
        ids={i:name for i,name in db.execute('SELECT image_id,name FROM images')}
        if set(ids.values())!=names:raise ValueError('Database and training manifest differ')
        counts={table:db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]
                for table in ('images','keypoints','descriptors','matches','two_view_geometries')}
        if {pid for pid, in db.execute('SELECT pair_id FROM two_view_geometries')}!=set(candidate_pairs):
            raise ValueError('Verified geometry coverage differs from training-only candidates')
        if counts['keypoints']!=4884 or counts['descriptors']!=4884:
            raise ValueError('Incomplete training feature records')
        for table in ('matches','two_view_geometries'):
            for pair, in db.execute('SELECT pair_id FROM '+table):
                if pair//2147483647 not in ids or pair%2147483647 not in ids:
                    raise ValueError('Pair contains an image outside the training partition')
        camera=list(db.execute('SELECT camera_id,model,width,height,params FROM cameras'))
        if len(camera)!=1 or camera[0][1:4]!=(0,960,540):
            raise ValueError('Unexpected initial training camera model')
        k=np.frombuffer(camera[0][4],np.float64)
        if not np.allclose(k,[856.7547169811321,480.,270.],atol=1e-7,rtol=0):
            raise ValueError('Expected locked pre-video7 focal prior for this controlled run')
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if 'pose_priors' in tables and db.execute('SELECT COUNT(*) FROM pose_priors').fetchone()[0]:
            raise ValueError('Fresh reconstruction must not inherit pose priors')
        if list(db.execute('PRAGMA foreign_key_check')):raise ValueError('Broken database references')
        if db.execute('SELECT COUNT(*) FROM two_view_geometries WHERE rows>=15').fetchone()[0]<3:
            raise ValueError('Insufficient verified training pairs')
    return records,manifest,complete,dict(counts,intrinsics=k.tolist(),source_counts=dict(Counter(r['source'] for r in records)))

def prepare(stage,output):
    stage,output=Path(stage).resolve(),Path(output).resolve()
    if output.is_relative_to(stage) or stage.is_relative_to(output):raise ValueError('Separate candidate directory required')
    if output.exists() and any(output.iterdir()):raise FileExistsError('Candidate already exists')
    records,manifest,complete,stats=validate_input(stage)
    hashes={str(stage/name):digest(stage/name) for name in ARTIFACTS}
    output.mkdir(parents=True)
    with readonly(stage/'database.db') as src,writable(output/'database.db') as dst:src.backup(dst)
    for name in ARTIFACTS[:-1]:shutil.copy2(stage/name,output/name)
    prepared=dict(manifest_hash=manifest['manifest_hash'],sampled=len(records),source_count=16,
        source_file_sha256=hashes,source_database_stats=stats,matching_completion=complete,
        snapshot_database_sha256_before_solve=digest(output/'database.db'),
        prepared_artifact_sha256={name:digest(output/name) for name in ARTIFACTS[:-1]},
        held_out_sources=['video7.mp4'],initialized_from_existing_model=False,
        training_partition=dict(manifest_hash=manifest['manifest_hash'],held_out_sources=['video7.mp4'],
                                training_sources=TRAINING,geometry_origin='fresh_training_only_global_mapping'),
        phase='prepared',runtime_published=False)
    verify_raw_sources(stage,prepared)
    save_json(output/'prepared.json',prepared)
    print(f'[holdout] Prepared {len(records)} training images, no video7: {output}',flush=True)

def run(stage,output):
    stage,output=Path(stage).resolve(),Path(output).resolve()
    if sys.platform=='win32' and getattr(pc,'__hash_map_backend__','std')=='std':
        raise ValueError('Use Linux GP to avoid Windows std-hash track-building pathology')
    prepared=json.loads((output/'prepared.json').read_text(encoding='utf-8'))
    require_training_origin(prepared)
    if (output/'global').exists() or (output/'positioning.json').exists():raise FileExistsError('Already started candidate')
    verify_raw_sources(stage,prepared)
    for name,sha in prepared['prepared_artifact_sha256'].items():
        if digest(output/name)!=sha:raise ValueError('Prepared artifact changed')
    database=output/'database.db'
    require_no_sqlite_sidecar(database)
    if digest(database)!=prepared['snapshot_database_sha256_before_solve']:raise ValueError('Prepared DB changed')
    records=read_rows(output/'frames.csv')
    names=[r['name'] for r in records]
    if len(names)!=4884 or {r['source'] for r in records}!=set(TRAINING):raise ValueError('Invalid prepared training set')
    opts=training_options(names)
    save_json(output/'provenance.json',dict(prepared,phase='global_positioning_only',pycolmap_version=pc.__version__,
        skip_bundle_adjustment=True,skip_retriangulation=True,old_camera_pose_input=None,
        native_options=opts.summary(),gpu_enabled=False,shared_calibration_verified=False))
    native=output/'global';native.mkdir()
    print('[holdout] Fresh16-source global positioning, no BA/retriangulation',flush=True)
    started=time.monotonic()
    models=pc.global_mapping(database,stage/'images',native,options=opts)
    if not models:raise RuntimeError('No positioning model returned')
    rec=max(models.values(),key=lambda r:r.num_reg_images())
    if rec.num_cameras()!=1 or rec.num_reg_images()<3 or rec.num_points3D()==0:raise ValueError('Empty/unexpected model')
    if not np.allclose(next(iter(rec.cameras.values())).params,prepared['source_database_stats']['intrinsics'],rtol=0,atol=1e-7):
        raise ValueError('Fixed initial camera parameters changed')
    if any(im.name not in set(names) for im in rec.images.values()):raise ValueError('Nontraining image in model')
    rec.update_point_3d_errors()
    final=output/'sparse/0';final.mkdir(parents=True);rec.write(final)
    report=summarize_model(rec,records)
    report.update(manifest_hash=prepared['manifest_hash'],phase='positioning_complete',elapsed_s=time.monotonic()-started,
        model_sha256={p.name:digest(p) for p in final.glob('*.bin')},
        source_file_sha256=prepared['source_file_sha256'],frames_sha256=digest(output/'frames.csv'),
        sources_sha256=digest(output/'sources.csv'),intrinsics=next(iter(rec.cameras.values())).params.tolist(),
        held_out_sources=['video7.mp4'],training_partition=prepared['training_partition'],
        initialized_from_existing_model=False,bundle_adjustment_done=False,retriangulation_done=False,
        navigation_accepted=False,runtime_published=False)
    verify_raw_sources(stage,prepared)
    save_json(output/('positioning.json' if report['numerically_valid'] else 'positioning_failed.json'),report)
    print(json.dumps({k:report[k] for k in ('registered','landmarks','mean_reprojection_px','elapsed_s','held_out_sources')},indent=2),flush=True)
    if not report['numerically_valid']:raise RuntimeError('Positioning numerical validation failed')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,default=STAGE)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only',action='store_true');modes.add_argument('--run-only',action='store_true')
    args=parser.parse_args()
    if not args.run_only:prepare(args.stage,args.output)
    if not args.prepare_only:run(args.stage,args.output)

if __name__=='__main__':main()
