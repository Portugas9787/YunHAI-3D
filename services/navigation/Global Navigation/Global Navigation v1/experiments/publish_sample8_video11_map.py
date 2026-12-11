"""Publish supplementary RGB coverage without modifying measured road topology."""
import json
import shutil

import numpy as np

from prepare_sample8_video11_views import BASE, OUT, ROOT
from extend_sample7_map import digest, load, save
from builder.supplemental_cache import prepare_supplemental_cache
from phone_pair_tools.map_store import read_map
from phone_pair_tools.reviewed_channels import geometry_fingerprint
from server import load_display_assets

DESTINATION = ROOT/'map/channel_navigation_sample8_video11_20261210'
SOURCES = ('route_sample8', 'video11')
LABELS = ROOT/'results/route_sample7_map_20261209/frozen_landmark_ids.npy'


def graph_support(graph, registered):
    edges = [edge for edge in graph['edges'] if edge['kind'] == 'observed']
    a, b = np.array([edge['path_relative_xy'] for edge in edges]).transpose(1,0,2)
    vec = b-a
    length2 = np.einsum('ij,ij->i',vec,vec)
    safe = np.where(length2>0,length2,1.)
    support = []
    for view in registered:
        point = np.asarray(view['xy'])
        progress = np.clip(np.einsum('ij,ij->i',point-a,vec)/safe,0,1)
        dist = np.linalg.norm(point-(a+progress[:,None]*vec),axis=1)
        j = int(np.argmin(dist))
        support.append(dict(time_s=view['time'],nearest_observed_edge=edges[j]['id'],
                            distance_map_units=float(dist[j])))
    return support


def extract(source, data, labels, world, evidence):
    frames = data['frames']
    chosen = []
    for i, view in enumerate(frames):
        if not view['valid']:
            continue
        center = np.array(view['center'])
        # Require another independently solved nearby view; discard isolated
        # or physically discontinuous registrations before adding descriptors.
        local = frames[max(0,i-3):i]+frames[i+1:i+4]
        if any(other['valid'] and
               np.linalg.norm(np.asarray(other['center'])-center)
               <= .05+.85*abs(other['time']-view['time']) for other in local):
            chosen.append(view)
    if not chosen:
        raise ValueError(f'{source} has no corroborated registrations')
    with np.load(OUT/f'{evidence}_features.npz',allow_pickle=False) as features:
        rows, counts = np.unique(features['frame_ids'],return_counts=True)
        enough = {int(i) for i,n in zip(rows,counts) if n>=24}
        selected = {v['frame'] for v in chosen} & enough
        chosen = [v for v in chosen if v['frame'] in selected]
        keep = np.isin(features['frame_ids'],list(selected))
        refs, reference_ids = np.unique(features['frame_ids'][keep],return_inverse=True)
        indices = features['world_indices'][keep]
        inventory = dict(ref_names=np.array([f'{source}_{i:06}.jpg' for i in refs]),
                         camera_ids=np.zeros(len(refs),dtype=np.int32),
                         ref_ids=reference_ids.astype(np.int32),
                         landmark_ids=labels[indices],xyz=world[indices].astype(np.float32),
                         desc=features['desc'][keep])
    assert chosen and len(chosen)==len(refs)
    report = dict(source=data['source'],sha256=data['source_sha256'],role='localization_only',
                  sampled=len(frames),registered=sum(view['valid'] for view in frames),
                  retained_views=len(chosen),added_descriptors=len(indices),
                  referenced_landmarks=len(set(inventory['landmark_ids'])))
    return inventory, report, chosen


def publish():
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    frozen = digest(BASE/'frozen.json')
    graph = load(BASE/'route_graph.json')
    geometry_sha = geometry_fingerprint(graph)
    assert geometry_sha == graph['reviewed_channels']['geometry_sha256']
    names = graph['localization_sources']
    assert 'video10.mp4' not in names and 'route_sample7.mp4' in names
    labels = np.load(LABELS)
    world = np.load(BASE/'sift/world.npy',mmap_mode='r')
    assert len(labels)==len(world)
    reports, support = [], {}
    with np.load(BASE/'supplemental.npz',allow_pickle=False) as inherited:
        arrays = {k:inherited[k] for k in inherited.files}
    axis = {'xyz','desc'}
    for source in SOURCES:
        path = ROOT/'videos'/f'{source}.mp4'
        evidence = f'{source}_reviewed' if source == 'route_sample8' else source
        data = load(OUT/f'{evidence}_poses.json')
        assert data['source']==path.name and data['source_sha256']==digest(path)
        assert data['frozen_sha256']==frozen and data['base']==BASE.name
        if source == 'video11':
            # The old run also moved between competing visual solutions in this
            # interval, despite the recording pausing and turning by one door.
            frames = data['frames']
            ambiguous = [v['frame'] for v in frames if v['valid'] and 22.7<=v['time']<=29.2]
            rejected = set(ambiguous)
            data['registration_review'] = dict(quarantined_frames=ambiguous)
            data['frames'] = [dict(frame=v['frame'],time=v['time'],valid=False)
                              if v['frame'] in rejected else v for v in frames]
        insert, details, registered = extract(source,data,labels,world,evidence)
        insert['ref_ids'] += len(arrays['ref_names'])
        for key, values in insert.items():
            arrays[key] = np.concatenate((arrays[key],values),axis=0) if key in axis else np.r_[arrays[key],values]
        findings = graph_support(graph,registered)
        support[path.name] = findings
        distances = [record['distance_map_units'] for record in findings]
        cell = graph['cell_width_new_map_units']
        details.update(measured_views_within_one_road_cell=sum(d<=cell for d in distances),
                       distance_to_existing_road_p50_p95=list(np.percentile(distances,[50,95])))
        if 'registration_review' in data:
            details['registration_review'] = data['registration_review']
        reports.append(details)
        names.append(path.name)
        graph['localization_only_sources'].append(path.name)
        graph['source_coverage'].append(dict(source=path.name,role='localization_only',
                                             sampled=details['sampled'],registered=details['registered'],
                                             unknown=details['sampled']-details['registered']))
    inherited_extension = load(BASE/'map_extension.json')
    prior = inherited_extension['source_file']
    for i, entry in enumerate(graph['source_coverage']):
        if entry == prior:
            sampled = inherited_extension['total_sampled']
            registered = inherited_extension['registered_samples']
            graph['source_coverage'][i] = dict(source=prior,role='route',sampled=sampled,
                                               registered=registered,unknown=sampled-registered)
    for role in ('localization','route','localization_only'):
        eligible = [r for r in graph['source_coverage']
                    if role == 'localization' or r['role'] == role]
        graph['source_role_counts'][role] = dict(
            sources=len(eligible), **{key:sum(r[key] for r in eligible)
                                      for key in ('sampled','registered','unknown')})
    assert geometry_fingerprint(graph)==geometry_sha

    stage = DESTINATION.with_name(DESTINATION.name + '.staging')
    if stage.exists():
        raise FileExistsError(stage)
    print('Preparing isolated map copy',flush=True)
    shutil.copytree(BASE,stage,ignore=shutil.ignore_patterns('supplemental','localization_cache',
                    'supplemental.npz','route_graph.json','map_extension.json','navigation_layer.json',
                    'navigation_prepare.json','navigation_source_assets.json','publication_result.json',
                    'initial_plan.json','candidate_plan.json','network.png'))
    save(stage/'route_graph.json',graph)
    np.savez_compressed(stage/'supplemental.npz',**arrays)
    tree = prepare_supplemental_cache(stage,stage/'supplemental.npz')
    include = stage/'supplemental'
    include.mkdir()
    shutil.copy2(tree,include/tree.name)
    shutil.copy2(tree.parent/'current',include/'current')
    report = dict(mode='incremental_existing_landmarks',source_file=inherited_extension['source_file'],
                  sources=reports,frozen_sha256=frozen,base=BASE.name,
                  inherited_extension=inherited_extension, geometry_sha256=geometry_sha,
                  route_graph_sha256=digest(stage/'route_graph.json'),
                  supplemental_sha256=digest(stage/'supplemental.npz'),
                  retained_views=sum(r['retained_views'] for r in reports),
                  added_descriptors=sum(r['added_descriptors'] for r in reports),
                  global_reference_views=len(arrays['ref_names']),
                  global_reference_descriptors=len(arrays['desc']),
                  graph_nodes=len(graph['nodes']),graph_edges=len(graph['edges']))
    save(stage/'map_extension.json',report)
    layout, _, _ = load_display_assets(read_map(stage))
    assert layout['initial_plan']['reachable'] and layout['geometry_status']=='passed'
    stage.rename(DESTINATION)
    save(OUT/'publication.json',report)
    save(OUT/'reviewed_walk_overlap.json',support)
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    publish()



