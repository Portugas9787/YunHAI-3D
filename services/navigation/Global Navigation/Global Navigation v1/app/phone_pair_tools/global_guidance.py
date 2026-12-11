"""Replan on the observed walking network; reuse the fixed version's bearing cues."""
from collections import deque
import math

import numpy as np

from .channel_geometry import guidance_course_indices
from .global_graph import plan_route, prepare_route_graph
from .route_guidance import RouteGuidance, bearing, wrapped


def _walking_course_indices(path, indices, cell):
    """Avoid announcing a U-turn at a tiny backing step introduced by a fresh snap."""
    if len(indices) < 3:
        return indices
    origin, tip, onward = (path[i] for i in indices[:3])
    incoming, outgoing = tip-origin, onward-tip
    approach = np.linalg.norm(incoming)
    departure = np.linalg.norm(outgoing)
    if (0 < approach <= 2*cell and departure > approach
            and incoming @ outgoing <= -.5*approach*departure):
        # Keep the original path for projection, walking cost and map rendering.
        return [indices[0], *indices[2:]]
    return indices


def _next_passage_direction(plan, cell, *, at_junction=False, allowance=None):
    segments = plan.get('guidance_segments_relative_xy', ())
    if len(segments) < 2:
        return None
    first, following = segments[:2]
    start = following[0]
    max_gap_cells = allowance if allowance is not None else .5*RouteGuidance.corridor if at_junction else 2.
    if math.dist(first[-1], start) > max_gap_cells*cell:
        return None
    if at_junction:
        # Use the first leg of the simplified walking course. A few keyframes
        # at the start of a visit can still lie on the same rounded corner.
        display = plan.get('navigation_path_segments_relative_xy')
        target = display[1][1] if display else following[guidance_course_indices(following, cell)[1]]
    else:
        target = next((p for p in following[1:] if math.dist(start, p) >= 3*cell), None)
    return np.asarray(target)-start if target is not None and math.dist(start, target) >= 3*cell else None


class GlobalGuidance:
    def __init__(self, graph, *, goal_node_id=None):
        # One session owns one immutable map snapshot. Replacing a map creates
        # a new guidance session; configuration and cached topology cannot drift.
        self._routing_graph = prepare_route_graph(graph) if 'edges' in graph else None
        self.graph = self._routing_graph._graph if self._routing_graph is not None else graph
        self.uses_reviewed_channels = self._routing_graph is not None and self._routing_graph._reviewed is not None
        area_nodes = set((graph.get('reviewed_channels') or {}).get('goal_area_nodes', ()))
        self.controller_xy = None
        self.goal = goal_node_id if goal_node_id is not None else graph['default_goal_node_id']
        self.reviewed = self._routing_graph._reviewed if self.uses_reviewed_channels else None
        self.arrival_region = self.reviewed.arrival_area if self.reviewed and self.goal == self.reviewed.goal else None
        self.goal_xy = next((np.asarray(n['xy'], dtype=float) for n in self.graph['nodes']
                             if n['id'] == self.goal), None)
        self.goal_entrances = {n['id']: np.asarray(n['xy'], dtype=float) for n in self.graph['nodes']
                               if n['id'] in area_nodes}
        self.cell = float(graph['cell_width_new_map_units'])
        self.guide = None
        self.plan = None
        self.last_plan_time = None
        self.initial_yaw = None
        self.near_since = None
        self.vicinity_since = None
        self.completed = None
        self.last_time = None
        self.revision = 0
        self.changed_plan = None
        self.previous_projection = None
        self.previous_xy = None
        self.previous_position_time = None
        self.walk_positions = deque(maxlen=64)

    def _walking_velocity(self, t, position):
        """Estimate motion from RGB positions even when a route is rebuilt."""
        samples = self.walk_positions
        if position is None:
            samples.clear()
            return None
        if samples:
            stamp, point = samples[-1]
            if t-stamp > .25+1e-9 or np.linalg.norm(position-point) > 1.5*self.cell:
                samples.clear()
            elif t == stamp:
                samples.pop()
        samples.append((t, position))
        while len(samples) > 1 and t-samples[1][0] >= .70:
            samples.popleft()
        elapsed = t-samples[0][0]
        return (position-samples[0][1])/elapsed if elapsed >= .4-1e-9 else None

    def _clear_association(self):
        self.previous_projection = None
        self.previous_xy = None
        self.previous_position_time = None

    def _association_hint(self, time_s, position):
        """Use only recent measured motion; camera gaze is not walking direction."""
        if self.previous_projection is None or position is None:
            return {}
        snap = self.graph.get('config', {}).get('max_snap_distance')
        if not isinstance(snap, (int, float)) or not math.isfinite(snap) or snap <= 0:
            self._clear_association()
            return {}
        dt = time_s - self.previous_position_time
        displacement = float(np.linalg.norm(position-self.previous_xy))
        if not 0 <= dt <= .25 or displacement > 2*snap + 1e-12:
            self._clear_association()
            return {}
        # Each measured position may project up to `snap` onto an observed edge.
        # This bounds network travel without broadening the spatial snap gate.
        return dict(previous_projection=self.previous_projection,
                    max_network_distance=displacement+2*snap)

    def _empty(self, state, forward):
        yaw = None
        if forward is not None:
            vector = np.asarray(forward, dtype=float)
            if vector.shape == (2,) and np.isfinite(vector).all() and np.linalg.norm(vector) >= math.sin(math.radians(10)):
                yaw = bearing(vector)
                if self.initial_yaw is None:
                    self.initial_yaw = yaw
        return dict(state=state, yaw_deg=yaw,
                    initial_delta_deg=wrapped(yaw-self.initial_yaw) if yaw is not None else None,
                    target_yaw_deg=None, turn_deg=None, display_turn_deg=None,
                    instruction=None, guidance_kind=None, route_direction_xy=None,
                    target_xy=None, progress_fraction=None, distance_cells=None)

    def update(self, time_s, xy, forward_xy, *, heading_only=False):
        t = float(time_s)
        old_controller_xy = self.controller_xy
        self.controller_xy = None
        self.changed_plan = None
        if self.last_time is not None and t < self.last_time:
            raise ValueError('Source timestamps must be monotonic.')
        continuous = self.last_time is not None and t-self.last_time <= .75
        vicinity_continuous = self.last_time is not None and t-self.last_time <= .25
        self.last_time = t
        if self.completed:
            return self._empty(self.completed, forward_xy)
        if not self.graph.get('navigation_enabled', True):
            self._clear_association()
            return self._empty('map_invalid', forward_xy)
        if xy is None:
            self.walk_positions.clear()
            self._clear_association()
            self.guide = None
            self.near_since = None
            self.vicinity_since = None
            return self._empty('heading_only' if heading_only else 'lost', forward_xy)
        base = self._empty('guiding', forward_xy)
        try:
            position = np.asarray(xy, dtype=float)
            if position.shape != (2,) or not np.isfinite(position).all():
                position = None
        except (TypeError, ValueError):
            position = None
        walking_velocity = self._walking_velocity(t, position)
        if position is not None and self.arrival_region is not None and self.arrival_region.contains(position):
            self.completed = 'arrived_vicinity'
            self.guide = None
            return dict(base, state=self.completed)
        goal_distance = (math.inf if position is None or self.goal_xy is None
                         else np.linalg.norm(position-self.goal_xy))
        in_vicinity = self.arrival_region is None and goal_distance <= 3.0*self.cell
        if in_vicinity:
            if not vicinity_continuous or self.vicinity_since is None:
                self.vicinity_since = t
        else:
            self.vicinity_since = None
        # Check topology on every measured position. The bearing controller's
        # wide fixed-route corridor must never mask a jump to another aisle.
        association_hint = self._association_hint(t, position)
        plan = plan_route(self._routing_graph if self._routing_graph is not None else self.graph,
                          xy, goal_node_id=self.goal,
                          **association_hint)
        active_reviewed = plan.get('reviewed_channel_id') is not None
        if plan['reachable'] and position is not None:
            self.controller_xy = plan.get('controller_xy', position.tolist())
        if plan['reachable'] and plan.get('start_projection') is not None and position is not None:
            self.previous_projection = plan['start_projection']
            self.previous_xy = position.copy()
            self.previous_position_time = t
        else:
            self._clear_association()
        publish = self.last_plan_time is None or t-self.last_plan_time >= 1.0
        old_edges = self.plan.get('chosen_edges', []) if self.plan else []
        new_edges = plan.get('chosen_edges', [])
        # Preserve turn anticipation while walking along the same path.
        # A changed branch creates a new route starting at the measured position.
        suffix = bool(new_edges and len(new_edges) <= len(old_edges)
                      and old_edges[-len(new_edges):] == new_edges)
        old_channels = self.plan.get('directed_channel_ids', []) if self.plan else []
        new_channels = plan.get('directed_channel_ids', [])
        # Raw edge suffixes change when noise moves a fix backwards across a
        # keyframe. A directed, junction-bounded chain suffix is the same route
        # only with current bounded association evidence and the same goal.
        directed_suffix = bool(new_channels and len(new_channels) <= len(old_channels)
                               and old_channels[-len(new_channels):] == new_channels)
        same_goal = self.plan is not None and self.plan.get('goal_node_id') == plan.get('goal_node_id')
        channel_suffix = directed_suffix and bool(association_hint) and continuous
        # Undirected edge IDs can match after destination reversal. Apply the
        # destination/direction guard to both the raw and channel suffix paths.
        suffix = same_goal and (suffix or channel_suffix) and (
            directed_suffix if old_channels or new_channels else True)
        if active_reviewed:
            before = self.plan.get('navigation_route_tokens', []) if self.plan else []
            after = plan.get('navigation_route_tokens', [])
            suffix = bool(same_goal and before and after and len(after) <= len(before)
                          and before[-len(after):] == after
                          and self.plan.get('guidance_frame_id') == plan.get('guidance_frame_id')
                          and continuous and old_controller_xy is not None and self.controller_xy is not None)
            if suffix and self.guide is not None and plan['navigation_projection'].get('floor_area_id'):
                # An open floor lets the start move sideways. Refresh its
                # direct approach before the old shortcut loses the walker.
                old_origin = self.guide.points[0]*self.cell
                suffix = np.linalg.norm(np.asarray(self.controller_xy)-old_origin) <= 2*self.cell
        reset = self.guide is None or not suffix or not plan['reachable']
        # A failed association clears the bearing controller every frame, but
        # an unchanged empty path needs only the normal periodic publication.
        # Still publish loss/recovery and a genuinely changed valid branch
        # immediately; raw per-frame guidance is never held or suppressed.
        publish = (publish or self.plan is None
                   or self.plan['reachable'] != plan['reachable']
                   or self.plan.get('reason') != plan.get('reason')
                   or (plan['reachable'] and reset))
        self.plan = plan
        if reset:
            self.guide = None
            path = np.asarray(plan.get('guidance_path_relative_xy', plan.get('path_relative_xy', [])), dtype=float)
            if plan['reachable'] and len(path) >= 2 and np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > 1e-8:
                route = dict(cell_width_new_map_units=self.cell, path_relative_xy=path.tolist())
                indices = plan.get('guidance_display_path_indices', plan.get('display_path_indices'))
                if indices is not None:
                    indices = _walking_course_indices(path, indices, self.cell)
                    route['course_path_indices'] = indices
                    if self.reviewed and self.reviewed.confirmed_areas:
                        route['interior_floor_turn_indices'] = [
                            i for a, i, b in zip(indices, indices[1:], indices[2:])
                            if self.reviewed.interior_bend(path[i], path[a], path[b])]
                if plan.get('first_passage_transition'):
                    next_direction = _next_passage_direction(plan, self.cell)
                    if next_direction is not None:
                        route['passage_exit_direction_xy'] = next_direction
                    # A very short join still just supplies the new bearing.
                    # A supported approach leg can also end at a real junction.
                    if np.linalg.norm(path[-1]-path[0]) >= RouteGuidance.corridor*self.cell:
                        exit_direction = _next_passage_direction(plan, self.cell, at_junction=True, allowance=2.)
                        if exit_direction is not None:
                            route['junction_exit_direction_xy'] = exit_direction
                            route['junction_notice_cells'] = 16.
                elif plan.get('first_transition_kind') == 'reviewed_alias':
                    next_direction = _next_passage_direction(plan, self.cell, at_junction=True)
                    if next_direction is not None:
                        route['junction_exit_direction_xy'] = next_direction
                self.guide = RouteGuidance(route)
                self.guide.initial_yaw = self.initial_yaw
                # A fresh plan can begin immediately before an intersection.
                # Its first leg is truncated, so do not impose the fixed-route
                # rule that reserves the first quarter of that original leg.
                if len(self.guide.turn_lead_limit):
                    lead = route.get('junction_notice_cells', 2.5*self.guide.corridor)
                    self.guide.turn_lead_limit[0] = max(self.guide.turn_lead_limit[0], lead)
        if publish:
            self.last_plan_time = t
            self.revision += 1
            self.changed_plan = dict(plan, revision=self.revision)
        exact = (self.arrival_region is None and plan['reachable'] and goal_distance <= .75*self.cell
                 and plan.get('cost', float('inf')) <= 2*self.cell)
        if exact:
            self.near_since = self.near_since if continuous and self.near_since is not None else t
            if t-self.near_since >= .4-1e-9:
                self.completed = 'arrived'
        else:
            self.near_since = None
        if self.completed is None and self.vicinity_since is not None and t-self.vicinity_since >= .4-1e-9:
            self.completed = 'arrived_vicinity'
        if self.completed:
            self.guide = None
            base['state'] = self.completed
            return base
        if active_reviewed and self.goal_entrances and plan['reachable']:
            entrance = self.goal_entrances.get(plan.get('goal_entrance_node_id'))
            at_entrance = (entrance is not None and position is not None and plan['cost'] <= 2*self.cell
                           and np.linalg.norm(position-entrance) <= 2*self.cell)
            if in_vicinity or (self.arrival_region is None and at_entrance):
                base['state'] = 'near_goal'
                return base
        if self.plan is None or not self.plan['reachable']:
            reason = self.plan.get('reason', '') if self.plan else ''
            base['state'] = 'ambiguous' if 'ambiguous' in reason else ('off_network' if 'snap' in reason or 'network' in reason else 'no_path')
            if in_vicinity and reason in ('off_network_start', 'ambiguous_start'):
                # Proximity is spatial only. Do not point toward the goal
                # across an unverified approach or relax the arrival gate.
                base['state'] = 'goal_vicinity'
            return base
        if exact:
            base['state'] = 'near_goal'
            return base
        if self.guide is None:
            base['state'] = 'no_path'
            return base
        result = self.guide.update(t, self.controller_xy if self.uses_reviewed_channels else xy, forward_xy,
                                   walking_velocity_xy=walking_velocity)
        if active_reviewed and result['state'] in ('arrived', 'near_goal'):
            # A semantic portal ends one coordinate segment, not the journey.
            # Continue with the next observed leg's bearing; the raw original
            # goal/dwell gate above is the only authority for arrival.
            parts = plan.get('guidance_segments_relative_xy', [])
            direction = (np.asarray(parts[1][1])-parts[1][0] if len(parts) > 1
                         else np.asarray(self.guide.points[-1])-self.guide.points[-2])
            yaw = result.get('yaw_deg')
            result['state'] = 'no_heading' if yaw is None else 'guiding'
            if yaw is not None:
                desired = bearing(direction); turn = wrapped(desired-yaw)
                bend = wrapped(desired-float(self.guide.course_yaw[-1]))
                reorient = abs(turn) > RouteGuidance.side_look_enter_deg
                angle = turn if reorient else bend if abs(bend) >= 45 else 0.
                result.update(target_yaw_deg=desired, turn_deg=turn, display_turn_deg=angle,
                              instruction=('turn_around' if abs(turn) >= 120 else
                                           'right' if angle > 0 else 'left' if angle < 0 else 'straight'),
                              guidance_kind='reorient' if reorient else 'bend' if angle else 'straight',
                              route_direction_xy=(direction/np.linalg.norm(direction)).tolist(),
                              target_xy=None)
        if result['state'] == 'arrived':
            # Arrival is decided only by the tighter global position+path gate.
            result['state'] = 'near_goal'
        # A temporal discontinuity or route conflict triggers an immediate retry
        # on the next valid frame; never continue an old cue through missing poses.
        if result['state'] in ('off_route', 'uncertain'):
            self.last_plan_time = None
            self.guide = None
            self._clear_association()
        return result
