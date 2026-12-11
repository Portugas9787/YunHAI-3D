"""Export a numerically/continuity-screened sample6 candidate without switching defaults."""
import argparse
import gc
import math
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pycolmap as pc
from PIL import Image

from build_channel_map_20261208 import ROOT, WORK, RAW, BASE, load, digest, save_json, model_hashes, checked_inputs, seal_inputs
sys.path.insert(0, str(ROOT / 'app'))
from builder import multi_geometry
from builder.assets import build_assets
from builder.route_network import build_network
from publish_all_videos_20261203 import geometry_gate, database_gate
from publish_holdout_20261204 import route_metadata, validate_route_network

OUTPUT = ROOT / 'map/channel_navigation_20261208'


def source_paths(info):
    inventory = load(ROOT / 'results/all_videos_20261203/input_inventory.json')
    paths = {item['name']: Path(item['path']) for item in inventory['selected']}
    paths['route_sample6.mp4'] = ROOT / 'videos/route_sample6.mp4'
    result = [paths[name] for name in info['sources']]
    for path in result:
        if digest(path) != info['sources'][path.name]:
            raise ValueError('Original training file changed: ' + path.name)
    return result


def prepare(candidate):
    seal_inputs()
    info, rows = checked_inputs()
    done = load(candidate / 'completed.json')
    matched = load(RAW/'matching.complete')
    if (done['manifest_hash'] != info['manifest_hash'] or matched['manifest_hash'] != info['manifest_hash']
            or done['training_database_sha256'] != matched['database_sha256']
            or done['matching_complete_sha256'] != digest(RAW/'matching.complete')):
        raise ValueError('Candidate/matching/training identities disagree')
    anchored=done['phase']=='anchored_route_bundle_adjusted'
    if anchored:
        parent=candidate.parent/'targeted_triangulated'
        parent_done=load(parent/'completed.json')
        if (not done['numerically_valid'] or not done['trajectory']['usable_continuity']
                or digest(parent/'completed.json')!=done['parent_completion_sha256']
                or model_hashes(parent/'sparse/0')!=done['parent_model_sha256']
                or parent_done['model_sha256']!=done['parent_model_sha256']
                or parent_done['manifest_hash']!=info['manifest_hash']
                or parent_done['training_database_sha256']!=done['training_database_sha256']):
            raise ValueError('Anchored BA screening or targeted-track parent lineage failed')
    if anchored and (done['all_poses_free_except_gauge'] is not False
                     or not math.isfinite(done['maximum_fixed_old_camera_matrix_change']) or done['maximum_fixed_old_camera_matrix_change']>1e-14
                     or not done['fixed_pose_invariants']['constructor']['finite']
                     or done['fixed_pose_invariants']['constructor']['rotation_max_abs']>1e-14
                     or done['fixed_pose_invariants']['constructor']['translation_max_abs']!=0
                     or not done['fixed_pose_invariants']['solver']['finite']
                     or done['fixed_pose_invariants']['solver']['rotation_max_abs']!=0
                     or done['fixed_pose_invariants']['solver']['translation_max_abs']!=0
                     or not done['fixed_pose_invariants']['fixed_intrinsics_unchanged']
                     or not done['fixed_pose_invariants']['registered_membership_unchanged']
                     or set(done['free_sources'])!={f'route_sample{i}.mp4' for i in range(1,7)}
                     or set(done['fixed_sources'])!=set(info['sources'])-set(done['free_sources'])):
        raise ValueError('Anchored BA policy does not match declared source roles/invariants')
    if (done['phase'] not in ('joint_bundle_adjusted','joint_bundle_adjusted_reregistered','anchored_route_bundle_adjusted')
            or not done['solver']['usable'] or (not anchored and not done['all_poses_free_except_gauge'])):
        raise ValueError('Require an actual usable free-pose BA checkpoint')
    if model_hashes(candidate / 'sparse/0') != done['model_sha256']:
        raise ValueError('Candidate model changed after completion')
    if digest(RAW / 'database.db') != load(RAW / 'matching.complete')['database_sha256']:
        raise ValueError('Matching database changed after completion')
    if digest(RAW / 'query_camera.json') != info['query_camera_sha256']:
        raise ValueError('Independent query prior changed')
    sources = source_paths(info)
    tuples = [(r['name'], r['frame'], r['time'], r['source'], r['source_id']) for r in rows]
    rec = pc.Reconstruction(candidate / 'sparse/0')
    checked = geometry_gate(rec, tuples, sources)
    database_gate(RAW, rec, tuples)
    baseline = load(BASE / 'frozen.json')
    roads = baseline['route_sources'] + ['route_sample6.mp4']
    roles = route_metadata(tuples, {im.name for im in rec.images.values() if im.has_pose}, roads)
    if (RAW / 'frozen.json').exists():
        existing = load(RAW / 'frozen.json')
        if existing['model_file_sha256'] != done['model_sha256'] or existing['modeling_manifest_hash'] != info['manifest_hash']:
            raise ValueError('Existing frozen map has different geometry or training identity')
        return
    shutil.copytree(candidate / 'sparse', RAW / 'sparse')
    frozen = multi_geometry._finish(rec, sources, tuples, RAW, 0, 0,
                hashes=[info['sources'][s.name] for s in sources], trajectory_check=True)
    camera_by_source = {}
    names = {r['name']: r['source'] for r in rows}
    for im in rec.images.values():
        if im.has_pose:
            if camera_by_source.setdefault(names[im.name], im.camera_id) != im.camera_id:
                raise ValueError('A source has inconsistent camera IDs')
    cameras = [dict(camera_id=c.camera_id, model=c.model_name, width=c.width,
                    height=c.height, params=c.params.tolist()) for c in rec.cameras.values()]
    frozen.pop('camera_model', None)
    frozen.pop('intrinsics', None)
    frozen.update(checked, **roles, model_file_sha256=done['model_sha256'],
        reference_cameras=cameras, reference_camera_by_source=camera_by_source,
        query_camera=load(RAW / 'query_camera.json'), query_camera_sha256=info['query_camera_sha256'],
        held_out_sources=info['held_out_sources'], held_out_sha256=info['held_out_sha256'],
        video7_is_training=False, video8_is_training=False,
        modeling_manifest_hash=info['manifest_hash'], source_inputs_sha256=digest(RAW / 'inputs.json'),
        input_integrity_sha256=digest(RAW / 'input_integrity.json'),
        training_database_sha256=digest(RAW / 'database.db'), completed_solver=done['solver'],
        matching_complete_sha256=done['matching_complete_sha256'],
        candidate_completion_sha256=digest(candidate / 'completed.json'),
        candidate_phase=done['phase'], post_ba_native_registration=done.get('post_ba_native_registration',[]),
        baseline_model_sha256=info['baseline_model_sha256'],
        old_camera_displacement_p50_p95_max=done['old_camera_displacement_p50_p95_max'],
        all_poses_free_except_gauge=done['all_poses_free_except_gauge'], physical_calibration_verified=False,
        fixed_sources=done.get('fixed_sources',[]),free_sources=done.get('free_sources',list(info['sources'])),
        maximum_fixed_old_camera_matrix_change=done.get('maximum_fixed_old_camera_matrix_change'),
        independent_validation_performed=False, independent_validation_sources=[],
        geometry_scope=done.get('geometry_policy','Training-only multiview registration, native track completion/merging and joint BA; no coordinate snapping'),
        coverage_warning='Recorded camera centerlines only. Missing observations/time gaps stay disconnected; no free-space or metric-accuracy claim.')
    save_json(RAW / 'frozen.json', frozen)
    save_json(RAW / 'frozen_publication.json', dict(frozen_sha256=digest(RAW / 'frozen.json'),
        candidate_completion_sha256=digest(candidate / 'completed.json')))


def assets():
    seal_inputs()
    info, rows = checked_inputs()
    frozen = load(RAW / 'frozen.json')
    if (model_hashes(RAW/'sparse/0') != frozen['model_file_sha256']
            or digest(RAW/'input_integrity.json') != frozen['input_integrity_sha256']
            or digest(RAW/'database.db') != frozen['training_database_sha256']
            or info['manifest_hash'] != frozen['modeling_manifest_hash']):
        raise ValueError('Frozen model or training inputs changed before asset construction')
    if digest(RAW / 'frozen.json') != load(RAW / 'frozen_publication.json')['frozen_sha256']:
        raise ValueError('Frozen metadata changed')
    if OUTPUT.exists():
        raise FileExistsError('Runtime candidate output exists')
    staging = WORK / 'runtime-ready'
    if staging.exists():
        raise FileExistsError('Incomplete runtime export retained')
    build_assets(RAW, staging)
    graph, plan = build_network(RAW, staging)
    if (digest(RAW/'database.db') != frozen['training_database_sha256']
            or model_hashes(RAW/'sparse/0') != frozen['model_file_sha256']
            or graph['map_frozen_sha256'] != digest(staging/'frozen.json')
            or graph['map_coordinates_sha256'] != digest(staging/'coordinates.json')):
        raise ValueError('Model/database or exported display identity changed during asset construction')
    rec = pc.Reconstruction(RAW / 'sparse/0')
    tuples = [(r['name'], r['frame'], r['time'], r['source'], r['source_id']) for r in rows]
    quality = validate_route_network(graph, tuples, {im.name for im in rec.images.values() if im.has_pose},
            reconstruction=rec, coordinates=load(staging / 'coordinates.json'), route_sources=frozen['route_sources'])
    del rec
    gc.collect()
    with Image.open(staging / 'planning_background.png') as image:
        if (image.size != (load(staging / 'coordinates.json')['size'],) * 2
                or image.info['map_frozen_sha256'] != graph['map_frozen_sha256']
                or image.info['map_coordinates_sha256'] != graph['map_coordinates_sha256']):
            raise ValueError('Clean background projection identity mismatch')
    if graph['geometry_status'] != 'passed' or not plan['reachable']:
        raise ValueError('Runtime graph failed continuity/reachability screen')
    if digest(staging / 'query_camera.json') != info['query_camera_sha256']:
        raise ValueError('Export changed query prior')
    from phone_pair_tools.map_store import read_map
    from tracker.navigation_assets import resolve_query_camera
    read_map(staging)
    query=resolve_query_camera(staging/'sparse/0',map_dir=staging)
    if not np.array_equal(query.params,load(RAW/'query_camera.json')['params']):
        raise ValueError('Runtime query camera interpretation differs from the frozen prior')
    save_json(staging / 'publication_result.json', dict(**quality,
        held_out_sources=info['held_out_sources'], training_sources=list(info['sources']),
        source_inputs_sha256=digest(RAW / 'inputs.json'), candidate_completion_sha256=frozen['candidate_completion_sha256'],
        background='clean projected point cloud in exact route coordinates',
        initial_plan_reachable=plan['reachable'], component_count=graph['component_count'],
        independent_validation_performed=False, default_pointer_changed=False))
    staging.rename(OUTPUT)
    print(str(OUTPUT), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'assets'))
    parser.add_argument('--candidate', type=Path, default=WORK / 'candidates/joint')
    parser.add_argument('--raw',type=Path,default=RAW)
    args = parser.parse_args()
    import build_channel_map_20261208 as build
    RAW=args.raw.resolve();build.RAW=RAW
    if args.stage == 'freeze':
        prepare(args.candidate)
    else:
        assets()
