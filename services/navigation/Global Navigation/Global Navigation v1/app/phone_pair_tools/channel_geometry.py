"""Conservative display courses and direct, evidence-backed duplicate intervals.

This is an annotation layer: it never inserts an edge, edits a measured point,
or changes routing cost. A channel stroke is not measured free-space width.
"""
from collections import defaultdict
import math

import numpy as np

from .route_guidance import course_nodes


def simplify_course_indices(points, tolerance, anchors=()):
    """Keep original vertices, mandatory junctions, bends and closed-leg turns."""
    if len(points) < 2:
        return list(range(len(points)))
    points = np.asarray(points, dtype=float)
    stops = sorted({0, len(points)-1, *anchors})
    result = set(stops)
    for first, last in zip(stops, stops[1:]):
        result.update(first+int(i) for i in course_nodes(points[first:last+1], tolerance))
    return sorted(result)


def guidance_course_indices(points, cell_width):
    """Use the established controller's coarse course for the active overlay.

    Network junction anchors remain in the graph/display metadata. Promoting
    each tiny junction split to an independent maneuver would fragment a real
    rounded turn into several sub-threshold turns and amplify tracking noise.
    """
    if len(points) < 2:
        return list(range(len(points)))
    scaled = np.asarray(points, dtype=float)/cell_width
    keep = np.r_[True, np.linalg.norm(np.diff(scaled, axis=0), axis=1) > 1e-8]
    original = np.flatnonzero(keep)
    scaled = scaled[keep]
    if len(scaled) < 2:
        return [0, len(points)-1]
    arc = float(np.linalg.norm(np.diff(scaled, axis=0), axis=1).sum())
    indices = original[course_nodes(scaled, min(5., .08*arc))]
    return sorted({0, len(points)-1, *(int(i) for i in indices)})


def _aligned(a, b, radius):
    """Whole measured intervals must overlap and agree, in either direction."""
    av, bv = a[1]-a[0], b[1]-b[0]
    al, bl = float(np.linalg.norm(av)), float(np.linalg.norm(bv))
    if min(al, bl) <= 1e-10 or min(al, bl)/max(al, bl) < .5:
        return None
    cosine = float(av @ bv)/(al*bl)
    if abs(cosine) < math.cos(math.radians(15)):
        return None
    def distance(point, line, delta, length):
        t = max(0., min(1., float((point-line[0]) @ delta)/(length*length)))
        return float(np.linalg.norm(point-line[0]-t*delta))
    if max(*(distance(p, b, bv, bl) for p in a),
           *(distance(p, a, av, al) for p in b)) > radius:
        return None
    return 1 if cosine > 0 else -1


def _duplicate_pairs(graph, nodes, observed, radius):
    # Split junction edges inherit evidence from their original measured pair.
    parts = defaultdict(list)
    for edge in observed:
        parts[edge.get('observed_edge_id', edge['id'])].append(edge)
    originals = []
    for ident, members in parts.items():
        endpoints = {e[side] for e in members for side in ('source', 'target')}
        ordered = sorted((nodes[n] for n in endpoints), key=lambda n: n['time_s'])
        a, b = ordered[0], ordered[-1]
        if a.get('sample_index') is None or b.get('sample_index') is None:
            continue
        originals.append(dict(id=ident, a=a, b=b, parts=members,
                              xy=np.asarray([a['xy'], b['xy']], dtype=float)))
    minimum = max(3, int(graph['config'].get('min_shared_landmarks', 3)))
    landmarks = {n['id']: set(n.get('landmark_ids', ())) for n in nodes.values()}
    if not originals or radius <= 0:
        return []
    lines = np.asarray([e['xy'] for e in originals])
    lows, highs = lines.min(axis=1), lines.max(axis=1)
    candidates = {}
    for i, first in enumerate(originals):
        nearby = np.flatnonzero(np.all(lows <= highs[i]+radius, axis=1)
                                & np.all(highs >= lows[i]-radius, axis=1))
        for j in nearby:
            j = int(j)
            if j <= i:
                continue
            second = originals[j]
            a, b, c, d = first['a'], first['b'], second['a'], second['b']
            # One continuous recording may contain two real sides of a U-turn.
            if (a.get('source_id'), a.get('walk_id')) == (c.get('source_id'), c.get('walk_id')):
                continue
            direction = _aligned(first['xy'], second['xy'], radius)
            if direction is None:
                continue
            if direction < 0:
                c, d = d, c
            if any(len(landmarks[x['id']] & landmarks[y['id']]) < minimum for x, y in ((a, c), (b, d))):
                continue
            heights = [(x.get('height'), y.get('height')) for x, y in ((a, c), (b, d))]
            if any((h is None) != (k is None) or (h is not None and abs(h-k) > graph['config']['height_tolerance'])
                   for h, k in heights):
                continue
            candidates[i, j] = direction
    # A pair of nearby images is insufficient: require a second consecutive
    # measured interval in both visits, with the same monotonic correspondence.
    starts, ends = defaultdict(list), defaultdict(list)
    for i, edge in enumerate(originals):
        starts[edge['a']['id']].append(i)
        ends[edge['b']['id']].append(i)
    supported = set()
    for (i, j), direction in candidates.items():
        first, second = originals[i], originals[j]
        next_first = starts[first['b']['id']]
        next_second = (starts[second['b']['id']] if direction > 0 else ends[second['a']['id']])
        for ni in next_first:
            for nj in next_second:
                key = tuple(sorted((ni, nj)))
                if candidates.get(key) != direction:
                    continue
                # Reject an interval pair that folds back immediately.
                u, v = first['xy'][1]-first['xy'][0], originals[ni]['xy'][1]-originals[ni]['xy'][0]
                if float(u @ v) <= 0:
                    continue
                supported.update(((i, j), key))
    pairs = set()
    for i, j in supported:
        for a in originals[i]['parts']:
            for b in originals[j]['parts']:
                if _aligned(np.asarray(a['path_relative_xy']), np.asarray(b['path_relative_xy']), radius) is not None:
                    pairs.add(tuple(sorted((a['id'], b['id']))))
    return sorted([list(pair) for pair in pairs])


def derive_channel_geometry(graph):
    """Return JSON-safe metadata; callers cache it only in an owned map snapshot.

    Direct equivalences are deliberately not unioned transitively. All raw
    observed edge IDs and junctions remain authoritative for reachability.
    """
    nodes = {node['id']: node for node in graph['nodes']}
    observed = [edge for edge in graph['edges'] if edge['kind'] == 'observed']
    incident = defaultdict(list)
    junctions = set()
    for edge in graph['edges']:
        if edge['kind'] == 'observed':
            for side in ('source', 'target'):
                incident[edge[side]].append(edge)
        else:
            junctions.update((edge['source'], edge['target']))
    anchors = junctions | {ident for ident in nodes if len(incident[ident]) != 2}
    # Candidate search describes overlap evidence, not navigable floor width.
    # Reuse the map's junction neighborhood, bounded by one display cell, while
    # keeping live pose projection under its separate original snap threshold.
    search_radius = min(float(graph['config'].get('junction_radius', graph['config']['max_snap_distance'])),
                        float(graph['cell_width_new_map_units']))
    pairs = _duplicate_pairs(graph, nodes, observed, search_radius)
    equivalent = defaultdict(set)
    for a, b in pairs:
        equivalent[a].add(b); equivalent[b].add(a)
    # Show one observed representative only when the entire interval has direct
    # support. Never hide a branch attachment or average displaced recordings.
    hidden, visible = {}, set()
    for edge in observed:
        matches = equivalent[edge['id']] & visible
        if matches and not ({edge['source'], edge['target']} & junctions):
            hidden[edge['id']] = min(matches)
        else:
            visible.add(edge['id'])
    tolerance = min(2*float(graph['cell_width_new_map_units']),
                    2*float(graph['config']['max_snap_distance']))
    visited, channels, identities = set(), [], {}
    for seed in observed:
        if seed['id'] in visited:
            continue
        start = seed['source'] if seed['source'] in anchors or seed['target'] not in anchors else seed['target']
        # Find a terminal backwards so a seed in the middle does not split a chain.
        cursor, edge = start, seed
        scanned = set()
        while cursor not in anchors and edge['id'] not in scanned:
            scanned.add(edge['id'])
            choices = [e for e in incident[cursor] if e['id'] != edge['id']]
            if not choices:
                break
            edge = choices[0]
            cursor = edge['target'] if edge['source'] == cursor else edge['source']
        if cursor in anchors:
            start, seed = cursor, edge
        channel_id, cursor, edge = 'c:'+seed['id'], start, seed
        fragment_points, fragment_edges = [], []
        def flush():
            if fragment_edges:
                keep = simplify_course_indices(fragment_points, tolerance)
                channels.append(dict(id=channel_id+':'+fragment_edges[0],
                                     path_relative_xy=[fragment_points[i] for i in keep],
                                     edge_ids=list(fragment_edges)))
                fragment_points.clear(); fragment_edges.clear()
        while edge['id'] not in visited:
            visited.add(edge['id'])
            direction = 1 if edge['source'] == cursor else -1
            identities[edge['id']] = [channel_id, direction]
            target = edge['target'] if direction > 0 else edge['source']
            if edge['id'] in visible:
                if not fragment_points:
                    fragment_points.append(list(nodes[cursor]['xy']))
                fragment_points.append(list(nodes[target]['xy']))
                fragment_edges.append(edge['id'])
            else:
                flush()
            if target in anchors:
                break
            choices = [e for e in incident[target] if e['id'] != edge['id'] and e['id'] not in visited]
            if not choices:
                break
            cursor, edge = target, choices[0]
        flush()
    return dict(schema_version=1, coordinate_frame='map_relative_xy', channels=channels,
                equivalent_edge_pairs=pairs, hidden_edge_representatives=hidden,
                edge_channel_ids=identities, anchor_node_ids=sorted(anchors),
                simplification_tolerance=tolerance, duplicate_search_radius=search_radius,
                raw_geometry_unchanged=True)
