"""Conservative A* routing over walked polylines, in arbitrary RGB map units.

The JSON graph is evidence of recorded walking, not an occupancy/free-space map.
Every nonzero edge follows an original consecutive pose segment. Cross-visit
junctions split two *intersecting* observed segments at one common XY; proximity
alone never adds a connector. Automatic junctions remain hypotheses, with their
support and rejection reasons serialized for review.
"""
import heapq
import math
from statistics import median
from types import MappingProxyType

import numpy as np

from .channel_geometry import derive_channel_geometry, guidance_course_indices
from .reviewed_channels import ReviewedChannels


def _xy(value):
    try:
        point = [float(value[0]), float(value[1])]
        return point if len(value) == 2 and all(map(math.isfinite, point)) else None
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _lerp(a, b, t):
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _project(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    square = dx * dx + dy * dy
    t = max(0., min(1., ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / square)) if square else 0.
    projected = _lerp(a, b, t)
    return t, projected, _distance(point, projected)


def _intersection(a, b, c, d, epsilon):
    """Return bounded segment parameters; parallel nearby lines do not intersect."""
    u, v = [b[0] - a[0], b[1] - a[1]], [d[0] - c[0], d[1] - c[1]]
    lu, lv = math.hypot(*u), math.hypot(*v)
    if min(lu, lv) <= epsilon:
        return None
    offset = [c[0] - a[0], c[1] - a[1]]
    denominator = _cross(u, v)
    cosine = max(-1., min(1., (u[0] * v[0] + u[1] * v[1]) / (lu * lv)))
    angle = math.degrees(math.acos(abs(cosine)))
    if abs(denominator) > lu * lv * 1e-9:
        t, s = _cross(offset, v) / denominator, _cross(offset, u) / denominator
        if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= s <= 1 + 1e-9:
            return max(0., min(1., t)), max(0., min(1., s)), angle
        return None
    # Coincident overlap can be joined only when landmark evidence also exists.
    if abs(_cross(offset, u)) / lu > epsilon:
        return None
    t0 = (offset[0] * u[0] + offset[1] * u[1]) / (lu * lu)
    t1 = t0 + (v[0] * u[0] + v[1] * u[1]) / (lu * lu)
    lo, hi = max(0., min(t0, t1)), min(1., max(t0, t1))
    if lo > hi + 1e-9:
        return None
    t = (lo + hi) / 2
    s, _, _ = _project(_lerp(a, b, t), c, d)
    return t, s, angle


def build_walked_graph(path_relative_xy, times_s, *, heights=None, landmark_ids=None,
                       valid=None, source_ids=None, cell_width=1.0, max_time_gap_s=.85, max_step=None,
                       junction_radius=None, auto_junctions=True,
                       min_visit_gap_s=4., min_shared_landmarks=3,
                       height_tolerance=None):
    """Build JSON-safe nodes/edges from ordered poses in one common map frame.

    Optional ``heights`` are projection onto the same reconstruction's vertical;
    ``landmark_ids[i]`` contains stable SfM point IDs visible in pose i. If supplied,
    shared landmarks and available, consistent heights are required for joins.
    ``source_ids`` identifies recordings and enables a per-recording time limit
    of max(max_time_gap_s, 1.5 * median sampled interval). The interval uses ALL
    supplied sample timestamps, including unregistered samples; callers must
    retain those samples with valid=False. Recording boundaries never add edges.
    Invalid samples, non-increasing times, time gaps and implausible motion break
    the temporal chain. No scale in this API is claimed to be metres.
    """
    count = len(path_relative_xy)
    arrays = [times_s, heights, landmark_ids, valid, source_ids]
    if any(values is not None and len(values) != count for values in arrays):
        raise ValueError("Per-pose arrays must have the same length.")
    if not math.isfinite(cell_width) or cell_width <= 0 or max_time_gap_s <= 0:
        raise ValueError("cell_width and max_time_gap_s must be positive.")
    source_labels = [str(value) for value in source_ids] if source_ids is not None else ["__single__"] * count
    sample_times = []
    for value in times_s:
        try:
            sample_times.append(float(value))
        except (TypeError, ValueError):
            sample_times.append(math.nan)
    source_intervals = {label: [] for label in source_labels}
    if source_ids is not None:
        for i in range(1, count):
            dt = sample_times[i] - sample_times[i - 1]
            if source_labels[i] == source_labels[i - 1] and math.isfinite(dt) and dt > 0:
                source_intervals[source_labels[i]].append(dt)
    sample_interval = {label: median(values) if values else None for label, values in source_intervals.items()}
    source_gap_limit = {label: max(float(max_time_gap_s), 1.5 * interval) if interval is not None
                        else float(max_time_gap_s) for label, interval in sample_interval.items()}
    nodes, breaks = [], []
    for i, (position, time) in enumerate(zip(path_relative_xy, times_s)):
        point = _xy(position)
        try:
            time = float(time)
        except (TypeError, ValueError):
            time = math.nan
        if point is None or not math.isfinite(time) or (valid is not None and not valid[i]):
            breaks.append({"sample_index": i, "reason": "invalid_pose"})
            continue
        height = None if heights is None or heights[i] is None else float(heights[i])
        if height is not None and not math.isfinite(height):
            height = None
        landmarks = [] if landmark_ids is None or landmark_ids[i] is None else sorted(set(map(str, landmark_ids[i])))
        nodes.append({"id": f"n{i}", "xy": point, "time_s": time, "sample_index": i,
                      "height": height, "landmark_ids": landmarks, "source_id": source_labels[i]})
    observations = [(a, b, b["time_s"] - a["time_s"], _distance(a["xy"], b["xy"]))
                    for a, b in zip(nodes, nodes[1:]) if b["sample_index"] == a["sample_index"] + 1]
    good = [(dt, step) for a, b, dt, step in observations
            if a["source_id"] == b["source_id"] and 0 < dt <= source_gap_limit[a["source_id"]] and step > 1e-12]
    typical = median(step for _, step in good) if good else float(cell_width)
    typical_speed = median(step / dt for dt, step in good) if good else typical / max_time_gap_s
    # Adaptive keyframes span different durations. A median displacement cap
    # incorrectly rejects ordinary longer intervals; derive the default cap
    # from speed and the longest permitted interval instead. The per-edge speed
    # gate below still uses that edge's actual dt. Explicit caps stay absolute.
    step_limit = float(max_step) if max_step is not None else typical_speed * max(source_gap_limit.values(), default=max_time_gap_s) * 6
    radius = float(junction_radius) if junction_radius is not None else typical * 2
    height_limit = float(height_tolerance) if height_tolerance is not None else radius * .5
    if not all(math.isfinite(x) and x > 0 for x in (step_limit, radius, height_limit)):
        raise ValueError("Distance thresholds must be finite and positive.")
    epsilon = max(1e-12, typical * 1e-8)
    temporal, walk = [], 0
    if nodes:
        nodes[0]["walk_id"] = walk
    for a, b in zip(nodes, nodes[1:]):
        dt, step = b["time_s"] - a["time_s"], _distance(a["xy"], b["xy"])
        reason = ("recording_boundary" if a["source_id"] != b["source_id"] else
                  "invalid_pose_gap" if b["sample_index"] != a["sample_index"] + 1 else
                  "non_increasing_time" if dt <= 0 else "time_gap" if dt > source_gap_limit[a["source_id"]] else
                  "implausible_step" if step > step_limit or step / dt > typical_speed * 6 else None)
        if reason:
            walk += 1
            breaks.append({"source": a["id"], "target": b["id"], "reason": reason,
                           "time_gap_s": dt, "distance": step})
        else:
            temporal.append({"id": f"e{len(temporal)}", "source": a["id"], "target": b["id"],
                             "kind": "observed", "cost": step, "path_relative_xy": [a["xy"], b["xy"]]})
        b["walk_id"] = walk
    node_map = {n["id"]: n for n in nodes}
    candidates, accepted, seen = [], [], set()

    def support(edge, time, point):
        visit = node_map[edge["source"]]["walk_id"]
        window = min(2., min_visit_gap_s * .4)
        # A sparse observed edge can cross the junction with both measured
        # endpoints outside the small spatial neighborhood. Keep those real
        # observations as evidence; do not invent interpolated support samples.
        measured = {ident: node_map[ident] for ident in (edge["source"], edge["target"])}
        measured.update((n["id"], n) for n in nodes if n["walk_id"] == visit
                        and abs(n["time_s"] - time) <= window and _distance(n["xy"], point) <= radius)
        return list(measured.values())

    for i, first in enumerate(temporal):
        a, b = node_map[first["source"]], node_map[first["target"]]
        for second in temporal[i + 1:]:
            c, d = node_map[second["source"]], node_map[second["target"]]
            if min(abs(a["time_s"] - d["time_s"]), abs(b["time_s"] - c["time_s"])) < min_visit_gap_s:
                continue
            hit = _intersection(a["xy"], b["xy"], c["xy"], d["xy"], epsilon)
            if hit is None:
                continue
            t, s, angle = hit
            point = _lerp(a["xy"], b["xy"], t)
            ta = a["time_s"] + (b["time_s"] - a["time_s"]) * t
            tb = c["time_s"] + (d["time_s"] - c["time_s"]) * s
            key = (round(point[0] / epsilon), round(point[1] / epsilon), round(ta, 6), round(tb, 6))
            if key in seen:
                continue
            seen.add(key)
            sa, sb = support(first, ta, point), support(second, tb, point)
            la = set().union(*(set(n["landmark_ids"]) for n in sa))
            lb = set().union(*(set(n["landmark_ids"]) for n in sb))
            shared = len(la & lb)
            spread_a = max((_distance(x["xy"], y["xy"]) for x in sa for y in sa), default=0)
            spread_b = max((_distance(x["xy"], y["xy"]) for x in sb for y in sb), default=0)
            height_a = None if a["height"] is None or b["height"] is None else a["height"] + t * (b["height"] - a["height"])
            height_b = None if c["height"] is None or d["height"] is None else c["height"] + s * (d["height"] - c["height"])
            height_delta = None if height_a is None or height_b is None else abs(height_a - height_b)
            reason = ("insufficient_overlap_support" if min(len(sa), len(sb)) < 2 or min(spread_a, spread_b) < typical * .75 else
                      "height_evidence_missing" if heights is not None and height_delta is None else
                      "height_mismatch" if height_delta is not None and height_delta > height_limit else
                      "insufficient_shared_landmarks" if landmark_ids is not None and shared < min_shared_landmarks else
                      "parallel_overlap_needs_landmarks" if landmark_ids is None and angle < 35 else None)
            eligible = reason is None
            if eligible and not auto_junctions:
                reason = "automatic_junctions_disabled"
            candidate = {"id": f"j{len(candidates)}", "source": first["source"], "target": second["source"],
                         "source_edge_id": first["id"], "target_edge_id": second["id"], "xy": point,
                         "accepted": eligible and bool(auto_junctions), "reason": reason or "automatic_evidence_supported",
                         "evidence": {"actual_segment_intersection": True, "crossing_angle_deg": angle,
                                      "visit_time_gap_s": abs(tb - ta), "support_samples": [len(sa), len(sb)],
                                      "support_spread": [spread_a, spread_b], "shared_landmark_count": shared,
                                      "landmarks_supplied": landmark_ids is not None, "height_difference": height_delta,
                                      "height_tolerance": height_limit, "human_confirmed": False}}
            candidates.append(candidate)
            if candidate["accepted"]:
                accepted.append((candidate, first, t, second, s, height_a, height_b, ta, tb))
    split = {edge["id"]: [(0., edge["source"]), (1., edge["target"])] for edge in temporal}

    def junction_node(candidate, edge, fraction, suffix, height, time):
        if fraction < 1e-9:
            return edge["source"]
        if fraction > 1 - 1e-9:
            return edge["target"]
        for existing_fraction, existing_id in split[edge["id"]]:
            if abs(existing_fraction - fraction) < 1e-9:
                return existing_id
        ident = candidate["id"] + suffix
        node = {"id": ident, "xy": candidate["xy"], "time_s": time, "sample_index": None,
                "height": height, "landmark_ids": [], "walk_id": node_map[edge["source"]]["walk_id"],
                "source_id": node_map[edge["source"]]["source_id"]}
        nodes.append(node)
        node_map[ident] = node
        split[edge["id"]].append((fraction, ident))
        return ident

    junction_edges = []
    for candidate, first, t, second, s, ha, hb, ta, tb in accepted:
        source = junction_node(candidate, first, t, "a", ha, ta)
        target = junction_node(candidate, second, s, "b", hb, tb)
        candidate["junction_node_ids"] = [source, target]
        junction_edges.append({"id": candidate["id"], "source": source, "target": target,
                               "kind": "junction", "cost": 0., "path_relative_xy": [candidate["xy"]],
                               "candidate_id": candidate["id"]})
    edges = []
    for edge in temporal:
        stops = sorted(split[edge["id"]])
        for part, ((_, source), (_, target)) in enumerate(zip(stops, stops[1:])):
            path = [node_map[source]["xy"], node_map[target]["xy"]]
            edges.append({**edge, "id": edge["id"] if len(stops) == 2 else f'{edge["id"]}.{part}',
                          "source": source, "target": target, "path_relative_xy": path,
                          "cost": _distance(*path), "observed_edge_id": edge["id"]})
    edges.extend(junction_edges)
    adjacency = {node["id"]: [] for node in nodes}
    for edge in edges:
        adjacency[edge["source"]].append(edge["target"])
        adjacency[edge["target"]].append(edge["source"])
    components = 0
    for node in nodes:
        if "component" in node:
            continue
        pending = [node["id"]]
        node["component"] = components
        while pending:
            for neighbor in adjacency[pending.pop()]:
                if "component" not in node_map[neighbor]:
                    node_map[neighbor]["component"] = components
                    pending.append(neighbor)
        components += 1
    original_nodes = [node for node in nodes if node["sample_index"] is not None]
    return {"schema_version": 1, "units": "arbitrary_map_units", "nodes": nodes, "edges": edges,
            "junction_candidates": candidates, "breaks": breaks, "component_count": components,
            "default_goal_node_id": original_nodes[-1]["id"] if original_nodes else None,
            "observed_starts": [node["id"] for node in original_nodes if not any(
                edge["target"] == node["id"] for edge in temporal)],
            "cell_width_new_map_units": float(cell_width),
            "config": {"max_time_gap_s": float(max_time_gap_s), "max_step": step_limit,
                       "source_sample_interval_s": sample_interval,
                       "source_max_time_gap_s": source_gap_limit,
                       "typical_step": typical, "max_snap_distance": typical * .75,
                       "junction_radius": radius, "height_tolerance": height_limit,
                       "min_visit_gap_s": float(min_visit_gap_s), "auto_junctions": bool(auto_junctions),
                       "min_shared_landmarks": int(min_shared_landmarks)}}


def _frozen_json(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _frozen_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_frozen_json(item) for item in value)
    return value


def _goal_tree(adjacency, goal):
    """Existing-edge shortest paths toward one fixed node; no projection links."""
    costs, onward, pending = {goal: 0.}, {}, [(0., goal)]
    while pending:
        cost, node = heapq.heappop(pending)
        if cost > costs[node]:
            continue
        for neighbor, length, edge_id in adjacency[node]:
            candidate = cost+length
            if candidate < costs.get(neighbor, math.inf):
                costs[neighbor] = candidate
                onward[neighbor] = (node, edge_id)
                heapq.heappush(pending, (candidate, neighbor))
    return MappingProxyType(costs), MappingProxyType(onward)


class PreparedRouteGraph:
    """Owned, read-only routing snapshot for a static runtime-map session.

    Construct a new snapshot when changing a map. Plain-dict ``plan_route``
    calls remain uncached and observe edits immediately; there is no global
    identity cache whose contents could become stale after a graph edit.
    """
    def __init__(self, graph):
        # Derive overlap evidence once before dropping millions of landmark
        # IDs. Per-frame projection/A* uses only this owned immutable snapshot.
        self._reviewed = ReviewedChannels(graph) if graph.get('reviewed_channels') is not None else None
        display = derive_channel_geometry(graph)
        if self._reviewed is not None:
            display = self._reviewed.display_geometry(display)
        routing = {**graph, 'display_geometry': display,
                   'nodes': [{key: value for key, value in node.items() if key != 'landmark_ids'}
                                     for node in graph['nodes']]}
        self._graph = _frozen_json(routing)
        self._nodes = MappingProxyType({n['id']: n for n in self._graph['nodes']})
        self._edges = MappingProxyType({e['id']: e for e in self._graph['edges']})
        equivalent = {}
        for first, second in self._graph['display_geometry']['equivalent_edge_pairs']:
            equivalent.setdefault(first, set()).add(second)
            equivalent.setdefault(second, set()).add(first)
        self._equivalent = MappingProxyType({key: frozenset(value) for key, value in equivalent.items()})
        self._coordinates = MappingProxyType({key: n['xy'] for key, n in self._nodes.items()})
        self._node_ids = tuple(self._coordinates)
        self._node_xy = np.asarray(list(self._coordinates.values()), dtype=float).reshape(-1, 2)
        self._node_xy.flags.writeable = False
        adjacent = {key: [] for key in self._nodes}
        for edge in self._graph['edges']:
            adjacent[edge['source']].append((edge['target'], edge['cost'], edge['id']))
            adjacent[edge['target']].append((edge['source'], edge['cost'], edge['id']))
        self._adjacency = MappingProxyType({key: tuple(value) for key, value in adjacent.items()})
        self._goal_cache = None
        self._observed = tuple(e for e in self._graph['edges'] if e['kind'] == 'observed')
        self._isolated = tuple(n for key, n in self._nodes.items() if not adjacent[key])
        endpoints = np.asarray([[self._coordinates[e['source']], self._coordinates[e['target']]]
                                for e in self._observed], dtype=float).reshape(-1, 2, 2)
        self._low = endpoints.min(axis=1)
        self._high = endpoints.max(axis=1)
        self._low.flags.writeable = self._high.flags.writeable = False
        self._coordinate_scale = float(np.max(np.abs(endpoints))) if endpoints.size else 1.

    def _onward_to(self, goal):
        # Bounded to one goal. This memoizes derived immutable costs, never
        # changes the graph, and is discarded with its owning map session.
        if self._goal_cache is None or self._goal_cache[0] != goal:
            self._goal_cache = (goal, *_goal_tree(self._adjacency, goal))
        return self._goal_cache[1:]

    def _nearby_edges(self, point, limit):
        # Broad phase only: keep a generous floating-point guard around each
        # bounding box. Every retained candidate still uses the original scalar
        # projection, math.hypot, snap gate and (distance, edge_id) tie ordering.
        guard = 16*np.finfo(float).eps*max(1., self._coordinate_scale, abs(point[0]), abs(point[1]), abs(limit))
        radius = limit + guard
        mask = ((self._low[:, 0]-radius <= point[0]) & (point[0] <= self._high[:, 0]+radius)
                & (self._low[:, 1]-radius <= point[1]) & (point[1] <= self._high[:, 1]+radius))
        return (self._observed[int(i)] for i in np.flatnonzero(mask))

    def _nearby_nodes(self, point, limit):
        guard = 16*np.finfo(float).eps*max(1., abs(point[0]), abs(point[1]), limit)
        mask = ((np.abs(self._node_xy[:, 0]-point[0]) <= limit+guard)
                & (np.abs(self._node_xy[:, 1]-point[1]) <= limit+guard))
        return (self._node_ids[int(i)] for i in np.flatnonzero(mask))


def prepare_route_graph(graph):
    """Compile a static JSON graph once; the returned snapshot owns its data."""
    return graph if isinstance(graph, PreparedRouteGraph) else PreparedRouteGraph(graph)


def _plan_observed_route(graph, current_xy=None, *, goal_xy=None, goal_node_id=None,
               current_time_s=None, max_snap_distance=None, current_height=None,
               previous_projection=None, max_network_distance=None):
    """A* from one bounded network projection to a fixed node/XY goal.

    ``current_time_s`` selects a recorded pose within half the allowed time gap
    and pins its visit, useful for replay evaluation. Without that evidence,
    equally plausible projections on unrelated edges are rejected. Returned
    geometry starts at the projection; no unobserved approach chord is added.
    Optional previous_projection is a successful prior start_projection, paired
    with a finite nonnegative max_network_distance. It can resolve only START
    ambiguity, through existing edges within that budget. The caller must reset
    this hint on lost localization, time gaps, or implausible position changes.
    """
    prepared = graph if isinstance(graph, PreparedRouteGraph) else None
    if prepared is not None:
        graph = prepared._graph
    nodes = prepared._nodes if prepared is not None else {node["id"]: node for node in graph["nodes"]}
    edges = graph["edges"]
    config = graph["config"]
    channel_geometry = graph['display_geometry'] if prepared is not None else derive_channel_geometry(graph)
    edge_map = prepared._edges if prepared is not None else {edge['id']: edge for edge in edges}
    equivalent = prepared._equivalent if prepared is not None else {}
    if prepared is None:
        for first, second in channel_geometry['equivalent_edge_pairs']:
            equivalent.setdefault(first, set()).add(second)
            equivalent.setdefault(second, set()).add(first)
    snap_limit = config["max_snap_distance"] if max_snap_distance is None else float(max_snap_distance)
    if not math.isfinite(snap_limit) or snap_limit < 0:
        raise ValueError("max_snap_distance must be finite and nonnegative.")
    if (previous_projection is None) != (max_network_distance is None):
        raise ValueError("previous_projection and max_network_distance must be supplied together.")
    if max_network_distance is not None:
        max_network_distance = float(max_network_distance)
        if not math.isfinite(max_network_distance) or max_network_distance < 0:
            raise ValueError("max_network_distance must be finite and nonnegative.")
    epsilon = max(1e-12, config["typical_step"] * 1e-8)
    if prepared is not None:
        # Neighbor tuples are immutable; only a handful of endpoint buckets
        # receive per-call virtual start/goal links and are copied below.
        adjacency = dict(prepared._adjacency)
        coordinates = dict(prepared._coordinates)
    else:
        adjacency = {ident: [] for ident in nodes}
        coordinates = {ident: node["xy"] for ident, node in nodes.items()}
        for edge in edges:
            for a, b in ((edge["source"], edge["target"]), (edge["target"], edge["source"])):
                adjacency[a].append((b, edge["cost"], edge["id"]))
    result = {"reachable": False, "reason": None, "path_relative_xy": [], "cost": None,
              "chosen_edges": [], "start_projection": None, "goal_node_id": goal_node_id,
              "cell_width_new_map_units": graph["cell_width_new_map_units"]}

    def fail(reason):
        return {**result, "reason": reason}

    if not nodes:
        return fail("empty_network")

    def accessible_from_previous(options):
        if not isinstance(previous_projection, dict):
            return []
        prior_xy = _xy(previous_projection.get("xy"))
        if prior_xy is None:
            return []
        prior_edge_id = previous_projection.get("edge_id")
        prior_fraction, distances = None, {}
        if prior_edge_id is not None:
            if not isinstance(prior_edge_id, str):
                return []
            edge = edge_map.get(prior_edge_id)
            if edge is None or edge['kind'] != 'observed':
                return []
            prior_fraction, _, offset = _project(prior_xy, coordinates[edge["source"]], coordinates[edge["target"]])
            if offset > epsilon:
                return []
            distances = {edge["source"]: prior_fraction * edge["cost"],
                         edge["target"]: (1 - prior_fraction) * edge["cost"]}
        else:
            ident = previous_projection.get("node_id")
            if not isinstance(ident, str) or ident not in nodes or _distance(prior_xy, coordinates[ident]) > epsilon:
                return []
            distances[ident] = 0.
        pending = [(cost, ident) for ident, cost in distances.items() if cost <= max_network_distance + epsilon]
        heapq.heapify(pending)
        while pending:
            cost, ident = heapq.heappop(pending)
            if cost > distances[ident]:
                continue
            for neighbor, length, _ in adjacency[ident]:
                candidate = cost + length
                if candidate <= max_network_distance + epsilon and candidate < distances.get(neighbor, math.inf):
                    distances[neighbor] = candidate
                    heapq.heappush(pending, (candidate, neighbor))
        accessible = []
        for option in options:
            _, ident, fraction, _, edge = option
            if edge is None:
                cost = distances.get(ident, math.inf)
            else:
                cost = min(distances.get(edge["source"], math.inf) + fraction * edge["cost"],
                           distances.get(edge["target"], math.inf) + (1-fraction) * edge["cost"])
                # An interior projection need not reach either endpoint first.
                if ident == prior_edge_id:
                    cost = min(cost, abs(fraction-prior_fraction) * edge["cost"])
            if cost <= max_network_distance + epsilon:
                accessible.append((option, cost))
        return accessible

    def compatible_initial_channel(options):
        """A supported tie may choose only equivalent existing onward routes."""
        goal_id = goal_node_id if goal_node_id is not None else graph.get('default_goal_node_id')
        if (goal_xy is not None and goal_node_id is None) or goal_id not in nodes:
            return False
        if any(a[4] is None or b[1] not in equivalent.get(a[1], ())
               for i, a in enumerate(options) for b in options[i+1:]):
            return False
        distances, onward = (prepared._onward_to(goal_id) if prepared is not None
                             else _goal_tree(adjacency, goal_id))
        routes = []
        for _, _, fraction, _, edge in options:
            endpoints = [(fraction*edge['cost']+distances.get(edge['source'], math.inf),
                          edge['source'], -1, fraction*edge['cost']),
                         ((1-fraction)*edge['cost']+distances.get(edge['target'], math.inf),
                          edge['target'], 1, (1-fraction)*edge['cost'])]
            cost, node, direction, partial = min(endpoints)
            if not math.isfinite(cost):
                return False
            route = [(edge['id'], direction)] if partial > epsilon else []
            while node != goal_id:
                target, ident = onward[node]
                segment = edge_map[ident]
                if segment['kind'] == 'observed' and segment['cost'] > epsilon:
                    route.append((ident, 1 if segment['source'] == node else -1))
                elif segment['cost'] > epsilon:
                    return False
                node = target
            routes.append(route)
        reference = routes[0]
        for route in routes[1:]:
            if len(route) != len(reference):
                return False
            for (a, da), (b, db) in zip(reference, route):
                if a != b and b not in equivalent.get(a, ()):
                    return False
                ea, eb = edge_map[a], edge_map[b]
                va = [da*(coordinates[ea['target']][i]-coordinates[ea['source']][i]) for i in (0, 1)]
                vb = [db*(coordinates[eb['target']][i]-coordinates[eb['source']][i]) for i in (0, 1)]
                if sum(x*y for x, y in zip(va, vb)) <= 0:
                    return False
        return True

    def project(point, label, height=None):
        options = []
        passage = None
        if (label == 'start' and height is None and prepared is not None and prepared._reviewed is not None
                and goal_xy is None and (goal_node_id or graph['default_goal_node_id']) == prepared._reviewed.goal):
            passage = prepared._reviewed.passage_projection(point, snap_limit)
        projection_edges = (() if passage is not None else
                            prepared._nearby_edges(point, snap_limit+epsilon) if prepared is not None else edges)
        for edge in projection_edges:
            if edge["kind"] != "observed":
                continue
            a, b = nodes[edge["source"]], nodes[edge["target"]]
            fraction, xy, distance = _project(point, a["xy"], b["xy"])
            if height is not None:
                if a["height"] is None or b["height"] is None:
                    continue
                projected_height = a["height"] + fraction * (b["height"] - a["height"])
                if abs(projected_height - height) > config["height_tolerance"]:
                    continue
            options.append((distance, edge["id"], fraction, xy, edge))
        # Isolated valid poses still permit a zero-length arrival or a disconnected result.
        if prepared is not None:
            isolated = prepared._isolated
        else:
            incident = {edge[side] for edge in edges for side in ("source", "target")}
            isolated = (node for node in nodes.values() if node["id"] not in incident)
        for node in isolated:
            if height is None or (node["height"] is not None and abs(node["height"] - height) <= config["height_tolerance"]):
                options.append((_distance(point, node["xy"]), node["id"], 0., list(node["xy"]), None))
        options.sort(key=lambda item: (item[0], item[1]))
        if passage is not None:
            best = (*passage, edge_map[passage[1]])
            options = [best]
        else:
            if not options or options[0][0] > snap_limit + epsilon:
                return None, "off_network_" + label
            best = options[0]
        margin = epsilon if best[0] <= epsilon else min(snap_limit * .15, config["typical_step"] * .1)
        contenders = [item for item in options if item[0] <= min(best[0] + margin, snap_limit + epsilon)]
        # Nearby endpoints are one junction only when zero/short observed edges
        # actually connect them locally. Global connectivity is insufficient.
        def endpoints(option):
            return {option[4]["source"], option[4]["target"]} if option[4] else {option[1]}
        local_radius = max(epsilon, min(snap_limit * 2, config["typical_step"] * .5))
        def same_local_junction(choices):
            if len(choices) <= 1:
                return True
            reference = choices[0]
            # A nearby accepted junction may need an observed connector that
            # is not itself a closest projection. Search all local graph nodes.
            nearby_nodes = prepared._nearby_nodes(reference[3], local_radius) if prepared is not None else nodes
            local_nodes = {ident for ident in nearby_nodes
                           if _distance(coordinates[ident], reference[3]) <= local_radius}
            connected = endpoints(reference) & local_nodes
            pending = list(connected)
            while pending:
                ident = pending.pop()
                for neighbor, _, _ in adjacency[ident]:
                    if neighbor in local_nodes and neighbor not in connected:
                        connected.add(neighbor)
                        pending.append(neighbor)
            return all(item[1] == reference[1] or endpoints(item) & connected for item in choices)

        association = {'association': 'reviewed_passage'} if passage is not None else {}
        # Preserve a supported raw recording interval through small lateral
        # pose noise. Every candidate still obeys the original spatial snap and
        # observed-network travel bound; no correspondence creates a connector.
        if not association and label == 'start' and previous_projection is not None and best[1] in equivalent:
            peers = [item for item in options if (item[1] == best[1] or item[1] in equivalent[best[1]])
                     and item[0] <= snap_limit+epsilon]
            accessible = accessible_from_previous(peers)
            if accessible and same_local_junction([item for item, _ in accessible]):
                nearest = best
                best, network_distance = min(accessible, key=lambda item: (item[1], item[0][0], item[0][1]))
                # An unrelated tied contender remains an ambiguity even when
                # one pair has duplicate evidence.
                if all(item[1] in (nearest[1], best[1]) or item[1] in equivalent.get(best[1], ())
                       or same_local_junction([best, item]) for item in contenders):
                    association = {'association': 'supported_channel_continuity',
                                   'network_distance_from_previous': network_distance,
                                   'nearest_edge_id': nearest[1], 'nearest_distance': nearest[0]}
                else:
                    best = nearest
        if not association and not same_local_junction(contenders):
            accessible = accessible_from_previous(contenders) if label == "start" and previous_projection is not None else []
            if not accessible or not same_local_junction([item for item, _ in accessible]):
                if (label == 'start' and prepared is not None and prepared._reviewed is not None
                        and (goal_node_id or graph['default_goal_node_id']) == prepared._reviewed.goal
                        and prepared._reviewed.supports_tie(contenders, previous_projection, max_network_distance)):
                    association = {'association': 'user_reviewed_same_channel',
                                   'equivalent_contender_count': len(contenders)}
                elif label == 'start' and previous_projection is None and compatible_initial_channel(contenders):
                    association = {'association': 'supported_channel_initial',
                                   'equivalent_contender_count': len(contenders)}
                else:
                    return None, "ambiguous_" + label
            else:
                best, network_distance = accessible[0]
                association = {"association": "bounded_previous_projection",
                               "network_distance_from_previous": network_distance}
        distance, ident, fraction, xy, edge = best
        if edge is None:
            return {"node_id": ident, "xy": xy, "distance": distance, "edge_id": None, **association}, None
        if fraction <= 1e-9 or fraction >= 1 - 1e-9:
            node_id = edge["source"] if fraction <= 1e-9 else edge["target"]
        else:
            node_id = "__" + label
            coordinates[node_id] = xy
            adjacency[node_id] = []
            for endpoint, cost in ((edge["source"], fraction * edge["cost"]),
                                   (edge["target"], (1 - fraction) * edge["cost"])):
                adjacency[node_id].append((endpoint, cost, edge["id"]))
                adjacency[endpoint] = list(adjacency[endpoint])
                adjacency[endpoint].append((node_id, cost, edge["id"]))
        return {"node_id": node_id, "xy": xy, "distance": distance, "edge_id": edge["id"],
                "edge_fraction": fraction, **association}, None

    if current_time_s is not None:
        if not math.isfinite(float(current_time_s)):
            return fail("invalid_timestamp")
        recorded = [n for n in nodes.values() if n["sample_index"] is not None]
        nearest = min(recorded, key=lambda n: abs(n["time_s"] - float(current_time_s)))
        if abs(nearest["time_s"] - float(current_time_s)) > config["max_time_gap_s"] / 2:
            return fail("timestamp_not_recorded")
        start = {"node_id": nearest["id"], "xy": list(nearest["xy"]), "distance": 0.,
                 "edge_id": None, "recorded_time_s": nearest["time_s"]}
    else:
        point = _xy(current_xy)
        if point is None:
            return fail("invalid_start")
        start, reason = project(point, "start", current_height)
        if reason:
            return fail(reason)
    result["start_projection"] = start
    if goal_node_id is not None or goal_xy is None:
        goal_id = goal_node_id if goal_node_id is not None else graph["default_goal_node_id"]
        if goal_id not in nodes:
            return fail("unknown_goal_node")
        goal = {"node_id": goal_id, "xy": list(nodes[goal_id]["xy"]), "edge_id": None, "distance": 0.}
    else:
        point = _xy(goal_xy)
        if point is None:
            return fail("invalid_goal")
        goal, reason = project(point, "goal")
        if reason:
            return fail(reason)
    result["goal_node_id"] = goal["node_id"]
    result["goal_projection"] = goal
    source, target = start["node_id"], goal["node_id"]
    if start["edge_id"] is not None and start["edge_id"] == goal["edge_id"] and source != target:
        cost = _distance(start["xy"], goal["xy"])
        adjacency[source] = list(adjacency[source])
        adjacency[target] = list(adjacency[target])
        adjacency[source].append((target, cost, start["edge_id"]))
        adjacency[target].append((source, cost, start["edge_id"]))
    costs, previous = {source: 0.}, {}
    queue = [(_distance(coordinates[source], coordinates[target]), 0., source)]
    while queue:
        _, cost, node = heapq.heappop(queue)
        if cost > costs[node] + epsilon:
            continue
        if node == target:
            break
        for neighbor, weight, edge_id in adjacency[node]:
            next_cost = cost + weight
            if next_cost < costs.get(neighbor, math.inf) - epsilon:
                costs[neighbor] = next_cost
                previous[neighbor] = (node, edge_id)
                heapq.heappush(queue, (next_cost + _distance(coordinates[neighbor], coordinates[target]), next_cost, neighbor))
    if target not in costs:
        return fail("disconnected")
    path_ids, chosen = [target], []
    while path_ids[-1] != source:
        parent, edge_id = previous[path_ids[-1]]
        path_ids.append(parent)
        chosen.append(edge_id)
    path = []
    for ident in reversed(path_ids):
        xy = coordinates[ident]
        if not path or _distance(path[-1], xy) > epsilon:
            path.append(list(xy))
    display_indices = guidance_course_indices(path, graph['cell_width_new_map_units'])
    directed_channels = []
    ordered_nodes = list(reversed(path_ids))
    ordered_edges = list(reversed(chosen))
    for first, last, ident in zip(ordered_nodes, ordered_nodes[1:], ordered_edges):
        edge = edge_map[ident]
        channel = channel_geometry['edge_channel_ids'].get(ident)
        if channel is None:
            token = ident  # Actual junction choice remains part of the route.
        else:
            vector = [coordinates[last][i]-coordinates[first][i] for i in (0, 1)]
            raw = [coordinates[edge['target']][i]-coordinates[edge['source']][i] for i in (0, 1)]
            sign = 1 if sum(a*b for a, b in zip(vector, raw)) >= 0 else -1
            token = channel[0]+('+' if sign*channel[1] > 0 else '-')
        if not directed_channels or directed_channels[-1] != token:
            directed_channels.append(token)
    return {**result, "reachable": True, "reason": "arrived" if costs[target] <= epsilon else "ok",
            "path_relative_xy": path, "cost": costs[target], "chosen_edges": ordered_edges,
            'display_path_relative_xy': [path[i] for i in display_indices],
            'display_path_indices': display_indices, 'directed_channel_ids': directed_channels}


def plan_route(graph, current_xy=None, **kwargs):
    """Match observations first, then optionally plan in the reviewed road layer."""
    if not isinstance(graph, PreparedRouteGraph) and graph.get('reviewed_channels') is not None:
        graph = prepare_route_graph(graph)
    raw = _plan_observed_route(graph, current_xy, **kwargs)
    reviewed = graph._reviewed if isinstance(graph, PreparedRouteGraph) else None
    if (reviewed is not None and kwargs.get('goal_xy') is None and kwargs.get('current_height') is None
            and kwargs.get('current_time_s') is None):
        floor = reviewed.floor_start(raw, current_xy, goal_id=kwargs.get('goal_node_id') or graph._graph['default_goal_node_id'])
        if floor is not None:
            return floor
    return reviewed.plan(raw, current_xy) if reviewed is not None else raw
