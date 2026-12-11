"""Export a conservative walking network in the localization map's XY frame."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image, ImageDraw

from phone_pair_tools.global_graph import build_walked_graph, plan_route
from .background import font
from .trajectory_quality import trajectory_diagnostics


def source_roles(manifest, sources, primary_source):
    """Validate an explicit road-source subset without changing mapping inputs."""
    explicit = 'route_sources' in manifest
    requested = manifest.get('route_sources', sources)
    if (not isinstance(requested, list) or not requested
            or any(not isinstance(s, str) or not s for s in requested)
            or len(set(requested)) != len(requested)
            or any(s not in sources for s in requested) or primary_source not in requested):
        # Legacy single-source manifests can have no source column. Only an
        # absent declaration keeps that existing unnamed-source convention.
        if not (not explicit and sources == [''] and primary_source == ''):
            raise ValueError('route_sources must be a nonempty list of exact, unique known source names including the primary recording')
    roads = [s for s in sources if s in requested]
    return dict(localization_sources=list(sources), route_sources=roads,
                localization_only_sources=[s for s in sources if s not in roads],
                route_sources_explicit=explicit)


def source_role_evidence(frames, registered, roles):
    """Keep complete sample/unknown accounting, including localization-only rows."""
    coverage = []
    for source in roles['localization_sources']:
        rows = [r for r in frames if r.get('source', '') == source]
        found = sum(r['name'] in registered for r in rows)
        coverage.append(dict(source=source, role='route' if source in roles['route_sources'] else 'localization_only',
                             sampled=len(rows), registered=found, unknown=len(rows)-found))
    counts = {}
    for role, names in (('localization', roles['localization_sources']), ('route', roles['route_sources']),
                        ('localization_only', roles['localization_only_sources'])):
        rows = [r for r in coverage if r['source'] in names]
        counts[role] = dict(sources=len(names), **{k: sum(r[k] for r in rows) for k in ('sampled','registered','unknown')})
    unknown = [dict(sample_index=i, name=r['name'], source=r.get('source', ''),
                    source_time_s=float(r['time']), frame=int(r['frame']))
               for i, r in enumerate(frames) if r['name'] not in registered]
    return dict(source_coverage=coverage, source_role_counts=counts, unknown_samples=unknown)


def _retain_route_sources(graph, route_sources, samples):
    """Delete non-road observations only; preserve all original scale/edge evidence."""
    graph['all_localization_breaks'] = list(graph['breaks'])
    kept = {n['id'] for n in graph['nodes'] if n['source_id'] in route_sources}
    original_edges = {e['observed_edge_id'] for e in graph['edges'] if e['kind'] == 'observed'
                      and e['source'] in kept and e['target'] in kept}
    candidates = {c['id']: c for c in graph['junction_candidates']
                  if c['source_edge_id'] in original_edges and c['target_edge_id'] in original_edges}
    graph['nodes'] = [n for n in graph['nodes'] if n['id'] in kept]
    graph['edges'] = [e for e in graph['edges'] if
                      (e['kind'] == 'observed' and e['observed_edge_id'] in original_edges)
                      or (e['kind'] == 'junction' and e['candidate_id'] in candidates
                          and candidates[e['candidate_id']]['accepted'])]
    graph['junction_candidates'] = list(candidates.values())
    graph['observed_starts'] = [n for n in graph['observed_starts'] if n in kept]
    graph['breaks'] = [b for b in graph['breaks'] if
                       ('sample_index' in b and samples[b['sample_index']]['source'] in route_sources)
                       or (b.get('source') in kept and b.get('target') in kept)]
    nodes = {n['id']: n for n in graph['nodes']}
    adjacency = {n: [] for n in nodes}
    for edge in graph['edges']:
        adjacency[edge['source']].append(edge['target'])
        adjacency[edge['target']].append(edge['source'])
    seen, count = set(), 0
    for node in graph['nodes']:
        if node['id'] in seen:
            continue
        pending = [node['id']]
        seen.add(node['id'])
        while pending:
            current = pending.pop()
            nodes[current]['component'] = count
            for other in adjacency[current]:
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
        count += 1
    graph['component_count'] = count


def build_network(stage, destination):
    stage, destination = Path(stage), Path(destination)
    layout = json.loads((destination/'coordinates.json').read_bytes())
    rec = pycolmap.Reconstruction(stage/'sparse/0')
    basis, origin = np.asarray(layout['basis']), np.asarray(layout['origin'])
    up = np.cross(basis[0], basis[1])
    registered = {im.name: im for im in rec.images.values() if im.has_pose}
    with (stage/'frames.csv').open(encoding='utf-8-sig', newline='') as handle:
        frames = list(csv.DictReader(handle))
    sources = list(dict.fromkeys(r.get('source', '') for r in frames))
    manifest = json.loads((destination/'frozen.json').read_bytes())
    primary_source = manifest.get('route_video', sources[0])
    if primary_source not in sources:
        raise ValueError(f'Primary navigation recording is missing: {primary_source}')
    roles = source_roles(manifest, sources, primary_source)
    frames.sort(key=lambda r: (sources.index(r.get('source', '')), float(r['time'])))
    # Road-source exclusion must never hide a failed mapping trajectory.
    records = [(r['name'], int(r['frame']), float(r['time']), r.get('source',''),
                int(r.get('source_id',0))) for r in frames]
    quality = trajectory_diagnostics(rec, records)
    positions, heights, landmarks, valid, times, samples = [], [], [], [], [], []
    offset, previous_source, last_time = 0., None, 0.
    for frame in frames:
        source, t = frame.get('source', ''), float(frame['time'])
        if previous_source is not None and source != previous_source:
            offset = last_time + 2.0
        previous_source = source
        times.append(t+offset)
        last_time = times[-1]
        image = registered.get(frame['name'])
        valid.append(image is not None)
        if image is not None:
            delta = image.projection_center()-origin
            positions.append((basis@delta).tolist())
            heights.append(float(up@delta))
            landmarks.append([int(p.point3D_id) for p in image.points2D if p.has_point3D()])
        else:
            positions.append([0., 0.])
            heights.append(0.)
            landmarks.append([])
        samples.append(dict(name=frame['name'], source=source, source_time_s=t,
                            frame=int(frame['frame'])))
    good = np.asarray(positions)[valid]
    cell = float(np.ptp(good, axis=0).max()/125.)
    graph = build_walked_graph(positions, times, heights=heights, landmark_ids=landmarks,
                              valid=valid, cell_width=cell,
                              source_ids=[sample['source'] for sample in samples])
    for node in graph['nodes']:
        i = node.get('sample_index')
        if i is not None and 0 <= i < len(samples):
            node.update(samples[i])
    # Derive existing scale and junction evidence from the same full inputs,
    # then delete excluded road observations. This preserves the legacy graph
    # configuration and actual segment splits instead of retuning on a subset.
    _retain_route_sources(graph, roles['route_sources'], samples)
    graph.update(roles, **source_role_evidence(frames, registered, roles))
    graph['sample_manifest_sha256'] = hashlib.sha256((stage/'frames.csv').read_bytes()).hexdigest()
    graph['route_scale_policy'] = 'Original graph scale from all localization samples; road selection only deletes observations and junctions'
    # The declared primary recording defines the destination even when old
    # map views precede it in an anchored expansion's database.
    primary = [n for n in graph['nodes'] if n.get('source') == primary_source]
    if not primary:
        raise ValueError(f'Primary navigation recording has no recovered poses: {primary_source}')
    graph['primary_source'] = primary_source
    graph['default_goal_node_id'] = primary[-1]['id']
    graph['start_node_id'] = primary[0]['id']
    for filename, key in (('coordinates.json','map_coordinates_sha256'), ('frozen.json','map_frozen_sha256')):
        graph[key] = hashlib.sha256((destination/filename).read_bytes()).hexdigest()
    graph['source_videos'] = roles['route_sources']
    graph['partial_coverage'] = bool(manifest.get('partial_coverage', False))
    graph['quarantined_intervals'] = manifest.get('quarantined_intervals', [])
    graph['trajectory_quality'] = quality
    graph['destination_gap_s'] = max(float(r['time']) for r in frames if r.get('source','') == primary_source)-primary[-1]['source_time_s']
    graph['navigation_enabled'] = quality['usable_continuity'] and graph['destination_gap_s'] <= .85
    graph['geometry_status'] = 'passed' if graph['navigation_enabled'] else 'failed'
    graph['geometry_error'] = '' if graph['navigation_enabled'] else '地图位置不连续或录像终点未恢复；仅供诊断，暂停导航提示。'
    graph['traversability'] = 'recorded camera centerlines only; no inferred free-space area or current obstacle clearance'
    graph['validation'] = 'reconstructed walked network; replay reports are separate, no surveyed pose ground truth'
    (destination/'route_graph.json').write_text(json.dumps(graph, ensure_ascii=False, separators=(',',':')), encoding='utf-8')
    plan = plan_route(graph, current_time_s=primary[0]['time_s'])
    plan['candidate_reachable'] = plan['reachable']
    plan['candidate_reason'] = plan['reason']
    candidate = dict(plan, diagnostic_only=True, geometry_status=graph['geometry_status'])
    (destination/'candidate_plan.json').write_text(json.dumps(candidate, ensure_ascii=False, indent=2), encoding='utf-8')
    if not graph['navigation_enabled']:
        plan.update(reachable=False, reason='map_invalid', path_relative_xy=[], cost=None, chosen_edges=[])
    (destination/'initial_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    render_network(graph, plan, destination/'network.png')
    return graph, plan


def render_network(graph, plan, output):
    points = np.asarray([n['xy'] for n in graph['nodes']])
    low, high = points.min(axis=0), points.max(axis=0)
    scale = 790/max(float(np.ptp(points, axis=0).max()), 1e-9)
    middle = (low+high)/2
    def px(point):
        return tuple((np.asarray(point)-middle)*[scale, -scale]+[500, 530])
    image = Image.new('RGB', (1000,1080), '#f8faf7')
    draw = ImageDraw.Draw(image)
    title = '全局导航试验 · 重建未通过连续性检查' if not graph.get('navigation_enabled',True) else '全局导航试验 · 已记录通道路网'
    if graph.get('navigation_enabled',True) and graph.get('partial_coverage'):
        title = '全局导航试验 · 部分覆盖路网'
    draw.text((28,20), title, font=font(27,True), fill='#153d43')
    draw.text((28,65), '灰线：重建路径   橙线：A* 候选路径   空白：未确认区域', font=font(19), fill='#536a70')
    for edge in graph['edges']:
        path = edge['path_relative_xy']
        if len(path)>1:
            draw.line([px(p) for p in path], fill='#b5c7c0', width=4)
    if plan.get('reachable') and len(plan['path_relative_xy'])>1:
        draw.line([px(p) for p in plan['path_relative_xy']], fill='#d4862f', width=6)
    nodes = {n['id']: n for n in graph['nodes']}
    if not graph.get('navigation_enabled',True):
        draw.text((28,94), '红虚线：最大位姿断点（禁止跨越，不是规划路线）', font=font(18), fill='#ad453a')
        # Separate recordings have an intentional gap, not a camera-position jump.
        breaks = [b for b in graph.get('breaks',[]) if b.get('source') in nodes and b.get('target') in nodes
                  and nodes[b['source']].get('source') == nodes[b['target']].get('source')]
        for item in sorted(breaks,key=lambda b:-b['distance'])[:3]:
            start,end = np.asarray(px(nodes[item['source']]['xy'])),np.asarray(px(nodes[item['target']]['xy']))
            for k in range(0,20,2):
                draw.line([tuple(start+(end-start)*k/20),tuple(start+(end-start)*(k+1)/20)],fill='#bb5145',width=3)
            center=(start+end)/2
            node = nodes[item['source']]
            sources = graph.get('source_videos', [])
            label = f"S{sources.index(node['source'])+1} " if node.get('source') in sources else ''
            label += f"{node.get('source_time_s',node['time_s']):.0f}s"
            draw.text(tuple(center),label,font=font(17,True),fill='#aa3a31')
    for key, letter, color in (('start_node_id','A','#157b7d'), ('default_goal_node_id','B','#c06d20')):
        x,y = px(nodes[graph[key]]['xy'])
        draw.ellipse((x-13,y-13,x+13,y+13), fill=color)
        draw.text((x,y), letter, font=font(16,True),fill='white',anchor='mm')
    route_status = '有候选路径' if plan.get('candidate_reachable',plan.get('reachable')) else '暂不连通'
    if not graph.get('navigation_enabled',True):
        route_status += '，地图未验收'
    draw.text((28,1000), f"连通部分：{graph.get('component_count', '?')}   A → B：{route_status}", font=font(23,True), fill='#153d43')
    draw.text((28,1040), '单目相对尺度；此图不是障碍物占据栅格，也不是独立定位精度测试。', font=font(17), fill='#536a70')
    image.save(output)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('map', type=Path)
    args = parser.parse_args()
    network, plan = build_network(args.stage, args.map)
    print(json.dumps(dict(nodes=len(network['nodes']), edges=len(network['edges']),
                          reachable=plan['reachable'], reason=plan.get('reason'), cost=plan.get('cost'))))
