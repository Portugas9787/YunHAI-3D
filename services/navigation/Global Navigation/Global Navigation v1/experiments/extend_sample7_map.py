"""Publish route_sample7 as verified views and walked segments in the existing map frame."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from builder.supplemental_cache import prepare_supplemental_cache
from phone_pair_tools.global_graph import _distance, _intersection, _lerp
from phone_pair_tools.map_store import read_map
from phone_pair_tools.reviewed_channels import geometry_fingerprint
from server import load_display_assets

EVIDENCE = ROOT / 'results/route_sample7_map_20261209'
OUTPUT = ROOT / 'map/channel_navigation_sample7_door_20261209'


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                               separators=(',', ':')), encoding='utf-8')


def add_walk(graph, frames, labels):
    nodes = {n['id']: n for n in graph['nodes']}
    time_offset = max(n['time_s'] for n in nodes.values()) + 10.
    sample_offset = max(n['sample_index'] or 0 for n in nodes.values()) + 1
    walk_id = max(n['walk_id'] for n in nodes.values()) + 1
    early = []
    for r in frames:
        if not (5.8 <= r['time'] <= 13.55 and r['valid']):
            continue
        if not early or r['xy'][1] < early[-1]['xy'][1] - .01:
            early.append(r)
    late = [r for r in frames if r['valid'] and r['time'] >= 27.50]
    assert len(early) > 15 and len(late) > 55
    old_edges = {e['id']: e for e in graph['edges'] if e['kind'] == 'observed'}
    visits = []
    for walk in (early, late):
        ids = []
        for a, b in zip(walk, walk[1:]):
            step = _distance(a['xy'], b['xy'])
            dt = b['time'] - a['time']
            if not (0 < dt <= .55 and 1e-6 < step <= .9*dt):
                if walk is early:
                    raise ValueError('Door visit has a discontinuous measured segment')
                continue
            for item in (a, b):
                ident = 's7n' + str(item['frame'])
                if ident not in nodes:
                    n = dict(id=ident, xy=item['xy'], time_s=time_offset+item['time'],
                             source_time_s=item['time'], source_id='route_sample7.mp4',
                             source='route_sample7.mp4', name=f"s7_{item['frame']:06}.jpg",
                             frame=item['frame'], sample_index=sample_offset+item['frame'],
                             height=item['height'], walk_id=walk_id,
                             landmark_ids=list(map(str, labels[item['world_indices']])))
                    nodes[ident] = n
                    graph['nodes'].append(n)
            ident = 's7e' + str(a['frame'])
            e = dict(id=ident, source='s7n'+str(a['frame']), target='s7n'+str(b['frame']),
                     kind='observed', cost=step, path_relative_xy=[a['xy'], b['xy']],
                     observed_edge_id=ident)
            graph['edges'].append(e)
            ids.append(e)
        visits.append(ids)
        walk_id += 1
    review = graph['reviewed_channels']
    review['alias_edge_groups'].append(dict(id='route_sample7_door_same_passage',
                                            edge_ids=[e['id'] for e in visits[0]]))

    # Add only exact intersections, with shared frozen landmarks and agreement
    # in height. All selected joins are outside the pre-existing alias boundaries.
    joins = []
    for old_id, source_t in (('e1601', 32.015), ('e1419', 39.001666666666665), ('e498', 44.255)):
        old = old_edges[old_id]
        new = min(visits[1], key=lambda e: abs(nodes[e['source']]['source_time_s']-source_t))
        if abs(nodes[new['source']]['source_time_s']-source_t) > .02:
            raise ValueError('Expected independent walking evidence was not retained')
        hit = _intersection(*old['path_relative_xy'], *new['path_relative_xy'], 1e-9)
        if hit is None:
            raise ValueError('The reviewed tracks do not cross')
        a, b, angle = hit
        pairs = [[nodes[e[k]] for k in ('source','target')] for e in (old,new)]
        landmark_sets = [set(pair[0]['landmark_ids']) | set(pair[1]['landmark_ids']) for pair in pairs]
        shares = len(landmark_sets[0] & landmark_sets[1])
        height = [p[0]['height'] + fraction*(p[1]['height']-p[0]['height'])
                  for p, fraction in zip(pairs, (a,b))]
        if shares < 15 or abs(height[0]-height[1]) > graph['config']['height_tolerance']:
            raise ValueError('Insufficient physical support at the reviewed crossing')
        point = _lerp(*old['path_relative_xy'], a)
        root_id = f's7j{len(joins)}'
        joint_nodes = []
        for i,(e, fraction, pair) in enumerate(zip((old,new),(a,b),pairs)):
            if min(fraction,1-fraction) < 1e-8:
                joint_nodes.append(e['source' if fraction < .5 else 'target'])
                continue
            ident = root_id + ('a' if i == 0 else 'b')
            node = dict(id=ident, xy=point, time_s=pair[0]['time_s']+fraction*(pair[1]['time_s']-pair[0]['time_s']),
                        sample_index=None, height=height[i], landmark_ids=[], walk_id=pair[0]['walk_id'],
                        source_id=pair[0]['source_id'])
            graph['nodes'].append(node)
            nodes[ident] = node
            graph['edges'].remove(e)
            graph['edges'].extend([
                dict(e, target=ident, path_relative_xy=[pair[0]['xy'],point],cost=_distance(pair[0]['xy'],point)),
                dict(e, id=e['id']+'-s7split', source=ident, path_relative_xy=[point,pair[1]['xy']],cost=_distance(point,pair[1]['xy'])),
            ])
            joint_nodes.append(ident)
        graph['edges'].append(dict(id=root_id, source=joint_nodes[0], target=joint_nodes[1],
                                   kind='junction', path_relative_xy=[point], cost=0., candidate_id=root_id))
        record = dict(id=root_id, old_edge=old_id, new_edge=new['id'], xy=point,
                      source_time_s=source_t, shared_landmarks=shares, crossing_angle_deg=angle,
                      height_difference=abs(height[0]-height[1]))
        joins.append(record)
    for key in ('source_coverage','localization_sources','route_sources'):
        graph[key].append('route_sample7.mp4')
    return visits, joins


def supplement(base, stage, labels, world, features, retained):
    frame_ids = features['frame_ids']
    select = np.isin(frame_ids, list(retained))
    features_labels = features['world_indices'][select]
    queries, refs = np.unique(frame_ids[select], return_inverse=True)
    with np.load(base/'supplemental.npz',allow_pickle=False) as bank:
        old_names = bank['ref_names']
        new_bank = dict(frozen_sha256=bank['frozen_sha256'],
                        camera_ids=np.r_[bank['camera_ids'], np.zeros(len(queries),dtype=np.int32)],
                        ref_names=np.r_[old_names,[f's7_{frame:06}.jpg' for frame in queries]],
                        ref_ids=np.r_[bank['ref_ids'],refs.astype(np.int32)+len(old_names)],
                        landmark_ids=np.r_[bank['landmark_ids'],labels[features_labels]],
                        xyz=np.vstack((bank['xyz'],world[features_labels].astype(np.float32))),
                        desc=np.vstack((bank['desc'],features['desc'][select])))
    np.savez_compressed(stage/'supplemental.npz',**new_bank)
    tree = prepare_supplemental_cache(stage,stage/'supplemental.npz')
    include = stage/'supplemental'
    include.mkdir()
    shutil.copy2(tree,include/tree.name)
    shutil.copy2(tree.parent/'current',include/'current')
    return len(queries), int(select.sum()), len(set(labels[features_labels]))


def main():
    data = load(EVIDENCE/'sample7_poses.json')
    base = ROOT/'map'/data['base']
    source = ROOT/'videos'/data['source']
    assert digest(base/'frozen.json') == data['frozen_sha256'] and digest(source) == data['source_sha256']
    graph = load(base/'route_graph.json')
    overlay = load(base/'reviewed_passages.json')
    graph.pop('display_geometry',None)
    labels = np.load(EVIDENCE/'frozen_landmark_ids.npy')
    world = np.load(base/'sift/world.npy',mmap_mode='r')
    assert len(labels) == len(world)
    stage = OUTPUT.with_suffix('.staging')
    if OUTPUT.exists() or stage.exists():
        raise FileExistsError('Preserving the existing sample7 candidate')
    visits, joins = add_walk(graph,data['frames'],labels)
    graph['reviewed_channels']['geometry_sha256'] = geometry_fingerprint(graph)
    overlay['geometry_sha256'] = graph['reviewed_channels']['geometry_sha256']
    shutil.copytree(base,stage,ignore=shutil.ignore_patterns('route_graph.json','reviewed_passages.json',
                    'supplemental.npz','supplemental','navigation_source_assets.json',
                    'navigation_prepare.json','navigation_layer.json','publication_result.json',
                    'initial_plan.json','candidate_plan.json','network.png'))
    retained = {r['frame'] for r in data['frames'] if r['valid']
                and r['time'] <= 13.55}
    with np.load(EVIDENCE/'sample7_verified_features.npz',allow_pickle=False) as features:
        views, count, landmarks = supplement(base,stage,labels,world,features,retained)
    save(stage/'route_graph.json',graph)
    save(stage/'reviewed_passages.json',overlay)
    report = dict(mode='incremental_existing_landmarks', source_file=source.name, source_sha256=data['source_sha256'],
                  frozen_sha256=data['frozen_sha256'], base=base.name, registered_samples=sum(r['valid'] for r in data['frames']),
                  total_sampled=len(data['frames']), retained_views=views, added_descriptors=count,
                  referenced_landmarks=landmarks, new_walked_edges=[len(v) for v in visits], joined_intersections=joins,
                  excluded_ambiguous_time_s=[13.55,27.50])
    save(stage/'map_extension.json',report)
    layout, _, _ = load_display_assets(read_map(stage))
    assert layout['initial_plan']['reachable'] and layout['geometry_status']=='passed'
    stage.rename(OUTPUT)
    save(EVIDENCE/'publication_door_views.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
