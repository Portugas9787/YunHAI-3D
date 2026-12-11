"""Causal horizontal bearing guidance along one recorded S-to-E polyline."""
from collections import deque
import math

import numpy as np


def bearing(vector):
    """Map +Y points forward and +X right. Clockwise bearings are positive."""
    return math.degrees(math.atan2(vector[0], vector[1]))


def wrapped(angle):
    return (angle + 180.0) % 360.0 - 180.0


def course_nodes(points, tolerance):
    """Douglas–Peucker indices; distance is measured to the bounded segment."""
    last = len(points) - 1
    keep = {0, last}
    pending = [(0, last)]
    while pending:
        first, end = pending.pop()
        if end <= first + 1:
            continue
        chord = points[end] - points[first]
        offsets = points[first+1:end] - points[first]
        length_sq = float(chord @ chord)
        if length_sq > 1e-12:
            along = np.clip(offsets @ chord / length_sq, 0., 1.)
            offsets = offsets - along[:, None]*chord
        distances = np.linalg.norm(offsets, axis=1)
        farthest = int(distances.argmax())
        # A closed leg needs an intermediate vertex even inside the tolerance.
        if distances[farthest] > tolerance or length_sq <= 1e-12:
            split = first + 1 + farthest
            keep.add(split)
            pending.extend(((first, split), (split, end)))
    return np.asarray(sorted(keep))


class RouteGuidance:
    """One instance per walk. All distances below use this map's grid cells."""
    lookahead = 9.0
    corridor = 8.0
    arrival = 2.0
    turn_notice_seconds = 3.2
    turn_preview_advance_seconds = .5
    turn_back_enter_deg = 120.
    turn_back_exit_deg = 85.
    side_look_enter_deg = 50.
    side_look_exit_deg = 45.
    side_look_immediate_deg = 65.
    side_look_hold_seconds = .35

    def __init__(self, route):
        self.cell_width = float(route["cell_width_new_map_units"])
        points = np.asarray(route["path_relative_xy"], dtype=float)
        if (not math.isfinite(self.cell_width) or self.cell_width <= 0 or
                points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all()):
            raise ValueError("Expected a finite XY path and positive grid cell width.")
        points = points / self.cell_width
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]
        points = points[keep]
        if len(points) < 2:
            raise ValueError("The route has no length.")
        self.points = points
        delta = np.diff(points, axis=0)
        self.length = np.linalg.norm(delta, axis=1)
        self.tangent = delta / self.length[:, None]
        self.arc = np.r_[0.0, np.cumsum(self.length)]
        self.conflict_arc = np.empty(0)
        if route.get("mode") == "demonstration":
            indices = route["evidence"]["conflict_path_indices"]
            if any(type(i) is not int or not 0 <= i < len(keep) for i in indices):
                raise ValueError("Invalid demonstration conflict index")
            self.conflict_arc = self.arc[(np.cumsum(keep)-1)[indices]]
        supplied = route.get('course_path_indices')
        if supplied is None:
            nodes = course_nodes(points, min(5., .08*self.arc[-1]))
        else:
            if (not isinstance(supplied, (list, tuple)) or len(supplied) < 2
                    or any(type(i) is not int or not 0 <= i < len(keep) for i in supplied)
                    or supplied[0] != 0 or supplied[-1] != len(keep)-1
                    or any(a >= b for a, b in zip(supplied, supplied[1:]))):
                raise ValueError('Course indices must be ordered original vertices including both endpoints.')
            nodes = np.unique((np.cumsum(keep)-1)[supplied])
        segments = np.diff(points[nodes], axis=0)
        self.course_arc = self.arc[nodes]
        self.course_yaw = np.degrees(np.arctan2(segments[:, 0], segments[:, 1]))
        passage_exit = route.get('passage_exit_direction_xy')
        self.passage_exit_yaw = bearing(passage_exit) if passage_exit is not None else None
        junction_exit = route.get('junction_exit_direction_xy')
        junction_yaw = bearing(junction_exit) if junction_exit is not None else None
        junction_angle = wrapped(junction_yaw-self.course_yaw[-1]) if junction_yaw is not None else 0.
        terminal_bend = 45. - 1e-6 <= abs(junction_angle) < self.turn_back_enter_deg
        self.junction_exit_yaw = junction_yaw if terminal_bend else None
        # Turn gently toward the new leg while approaching a bend. Lane width
        # sets the transition distance, capped so adjacent bends stay distinct.
        spans = np.diff(self.course_arc)
        self.bend_width = np.minimum(1.5*self.corridor, .4*np.minimum(spans[:-1], spans[1:]))
        self.bend_center = self.course_arc[1:-1] - .5*self.bend_width
        self.arrival_radius = min(self.arrival, .15*self.arc[-1])
        self.short_final_approach = (not terminal_bend and len(segments) > 1 and self.arc[-1] > 3*self.corridor
                                     and np.linalg.norm(segments[-1]) <= self.corridor)
        # A walking instruction belongs to a junction, independent of where
        # the camera happens to point. Ignore small doglegs in the grid path.
        bend_angles = wrapped(np.diff(self.course_yaw))
        significant = np.abs(bend_angles) >= 45. - 1e-6
        floor_turns = route.get('interior_floor_turn_indices', ())
        if floor_turns:
            floor_nodes = (np.cumsum(keep)-1)[list(floor_turns)]
            significant &= ~np.isin(nodes[1:-1], floor_nodes)
        if self.short_final_approach:
            significant[-1] = False
        vertices = self.course_arc[1:-1][significant]
        self.turn_angles = bend_angles[significant]
        # Reserve the first quarter of each incoming leg. Closely spaced
        # junctions should still give distinct, sequential instructions.
        self.turn_lead_limit = np.minimum(6.5*self.corridor, .75*spans[:-1][significant])
        self.turn_approach_length = spans[:-1][significant]
        self.turn_exit = vertices + np.minimum(.5*self.corridor, .25*spans[1:][significant])
        self.turn_vertices = vertices
        self.turn_course_indices = np.flatnonzero(significant)
        if terminal_bend:
            # Use the two confirmed tangents for the instruction. The coordinate
            # transition itself has no arc length and is never a walking edge.
            self.turn_vertices = np.append(self.turn_vertices, self.arc[-1])
            self.turn_angles = np.append(self.turn_angles, junction_angle)
            limit = route.get('junction_notice_cells', 6.5*self.corridor)
            self.turn_lead_limit = np.append(self.turn_lead_limit, min(limit, .75*spans[-1]))
            self.turn_approach_length = np.append(self.turn_approach_length, spans[-1])
            self.turn_exit = np.append(self.turn_exit, self.arc[-1])
            self.turn_course_indices = np.append(self.turn_course_indices, len(spans)-1)
        self.active_turn = None
        self.turn_back_sign = None
        self.turn_announced_at = None
        self.progress_history = deque()
        self.side_look = None
        self.initial_yaw = None
        self.last_arc = None
        self.last_xy = None
        self.last_fix_time = None
        self.start_time = None
        self.last_time = None
        self.near_since = None

    def junction_geometry(self):
        """Point and the two oriented legs of the currently announced road turn."""
        i = self.active_turn
        if i is None or abs(self.turn_angles[i]) >= self.turn_back_enter_deg:
            return None
        leg = self.turn_course_indices[i]
        j = int(np.searchsorted(self.arc, self.turn_vertices[i]))
        incoming = self.course_yaw[leg]
        outgoing = wrapped(incoming + self.turn_angles[i])
        angles = np.radians([incoming, outgoing])
        lines = np.column_stack((np.sin(angles), np.cos(angles)))
        return self.points[j]*self.cell_width, lines[0], lines[1]

    def _course_at(self, s):
        bends = self.course_arc[1:-1]
        if len(self.bend_center):
            j = int(np.argmin(np.abs(self.bend_center-s)))
            width = self.bend_width[j]
            offset = s - self.bend_center[j]
            if abs(offset) < width:
                u = .5 + .5*offset/width
                weight = u*u*(3.-2.*u)
                change = wrapped(self.course_yaw[j+1] - self.course_yaw[j])
                return float(wrapped(self.course_yaw[j] + weight*change))
        return float(self.course_yaw[np.searchsorted(bends, s, side="right")])

    def _forward_speed(self, t, s):
        # Route progress is in cells. Use an interval of confirmed positions
        # so a single quantized grid step doesn't determine the warning time.
        history = self.progress_history
        if history and t-history[-1][0] > .4:
            history.clear()
        if history and t == history[-1][0]:
            history.pop()
        history.append((t, s))
        while len(history) > 1 and history[1][0] <= t-1.0:
            history.popleft()
        elapsed = t-history[0][0]
        return max(0., (s-history[0][1])/elapsed) if elapsed >= .4 else 0.

    def _maneuver_at(self, s, previous, speed, extra_preview):
        # Once announced, a pause or slowdown doesn't push the cue back.
        if previous is not None and self.turn_announced_at-2 <= s <= self.turn_exit[previous]:
            return previous
        notice = max(2.5*self.corridor, self.turn_notice_seconds*speed)
        gap = self.turn_vertices-s
        lead = np.minimum(notice, self.turn_lead_limit)
        if extra_preview > 0.:
            # Stay within the incoming leg, especially between adjacent bends.
            lead = np.minimum(lead+extra_preview, np.maximum(self.turn_lead_limit, self.turn_approach_length))
        matches = np.flatnonzero((gap >= 0) & (gap <= lead))
        if len(matches):
            self.turn_announced_at = s
            return int(matches[0])
        return None

    def _needs_side_correction(self, t, turn, previous):
        """Confirm moderate looks over several fixes, then allow room to recenter."""
        side = math.copysign(1., turn)
        since, active = t, False
        if previous is not None and previous[0] == side:
            _, since, active = previous
        magnitude = abs(turn)
        if magnitude <= (self.side_look_exit_deg if active else self.side_look_enter_deg):
            return False
        active = active or magnitude >= self.side_look_immediate_deg or t-since >= self.side_look_hold_seconds
        self.side_look = (side, since, active)
        return active

    def update(self, time_s, xy, forward_xy, *, heading_only=False, walking_velocity_xy=None):
        """Consume one source timestamp, a map-relative XY and projected unit camera forward.

        The forward vector must retain its horizontal length. Pass None for a
        missing pose. No previous instruction is carried across a missing frame.
        """
        t = float(time_s)
        if not math.isfinite(t) or (self.last_time is not None and t < self.last_time):
            raise ValueError("Use monotonically increasing source timestamps and a new instance for each replay.")
        # Require consecutive nearby fixes before confirming arrival.
        continuous = self.last_time is not None and t-self.last_time <= .75
        near_since = self.near_since if continuous else None
        self.near_since = None
        previous_turn = self.active_turn if continuous else None
        self.active_turn = None
        last_back_sign = self.turn_back_sign if continuous else None
        self.turn_back_sign = None
        previous_side = self.side_look if self.last_time is not None and t-self.last_time <= .25 else None
        self.side_look = None
        self.last_time = t
        if self.start_time is None:
            self.start_time = t
        out = dict(state="lost", yaw_deg=None, initial_delta_deg=None, target_yaw_deg=None,
                   turn_deg=None, display_turn_deg=None, instruction=None, guidance_kind=None, route_direction_xy=None,
                   target_xy=None, progress_fraction=None,
                   distance_cells=None)
        if xy is None:
            if heading_only and self.initial_yaw is not None:
                forward = np.asarray(forward_xy, dtype=float)
                if forward.shape == (2,) and np.isfinite(forward).all() and np.linalg.norm(forward) >= math.sin(math.radians(10)):
                    yaw = bearing(forward)
                    out.update(state="heading_only", yaw_deg=yaw, initial_delta_deg=wrapped(yaw - self.initial_yaw))
            return out
        pos = np.asarray(xy, dtype=float) / self.cell_width
        if pos.shape != (2,) or not np.isfinite(pos).all():
            return out
        forward = np.asarray(forward_xy, dtype=float)
        if forward.shape == (2,) and np.isfinite(forward).all() and np.linalg.norm(forward) >= math.sin(math.radians(10)):
            out["yaw_deg"] = bearing(forward)
            if self.initial_yaw is None:
                self.initial_yaw = out["yaw_deg"]
            out["initial_delta_deg"] = wrapped(out["yaw_deg"] - self.initial_yaw)

        offsets = pos - self.points[:-1]
        along = np.clip(np.einsum("ij,ij->i", offsets, self.tangent), 0, self.length)
        distances = np.linalg.norm(offsets - along[:, None]*self.tangent, axis=1)
        arcs = self.arc[:-1] + along
        nearest = float(np.min(distances))
        out["distance_cells"] = nearest
        if nearest > self.corridor:
            out["state"] = "off_route"
            return out

        # Match near the last accepted arc, in either direction. Time and actual
        # observed displacement constrain a jump to a nearby parallel route leg.
        if self.last_arc is None:
            anchor = 0.0
            dt = t - self.start_time
            window = 12.0 + 35.0*dt
        else:
            anchor = self.last_arc
            dt = t - self.last_fix_time
            moved = np.linalg.norm(pos - self.last_xy)
            window = min(3.0 + 35.0*dt, 4.0 + 2.2*moved)
        plausible = (np.abs(arcs - anchor) <= window) & (distances <= min(self.corridor, nearest + 1.5))
        indices = np.flatnonzero(plausible)
        if not len(indices):
            out["state"] = "uncertain"
            return out
        # Use distance first, with a small arc continuity penalty for near ties.
        scores = distances[indices]**2 + .025*(arcs[indices] - anchor)**2
        best = int(indices[np.argmin(scores)])
        s = float(arcs[best])
        if dt > 1.0 and np.any(plausible & (np.abs(arcs - s) > 2*self.lookahead) &
                              (distances <= distances[best] + 1.0)):
            out["state"] = "uncertain"
            return out
        self.last_arc, self.last_xy, self.last_fix_time = s, pos, t
        speed = self._forward_speed(t, s)
        out.update(progress_fraction=float(s / self.arc[-1]), distance_cells=float(distances[best]))
        # Keep the measured location on screen; withhold directions toward a
        # demonstrated edge that conflicts with the occupancy observations.
        if self.conflict_arc.size and np.any((self.conflict_arc >= s-1.) &
                                              (self.conflict_arc <= s+self.lookahead)):
            out["state"] = "route_conflict"
            return out
        remaining = self.arc[-1] - s
        preview_passage = self.passage_exit_yaw is not None and remaining <= .5*self.corridor
        at_junction = self.junction_exit_yaw is not None and remaining <= self.arrival_radius
        to_end = np.linalg.norm(pos-self.points[-1])
        on_final_approach = self.short_final_approach and s >= self.course_arc[-2] and to_end <= self.corridor
        if not (preview_passage or at_junction) and (remaining <= self.arrival_radius or on_final_approach):
            out["state"] = "near_goal"
            if remaining <= self.arrival_radius and to_end <= self.arrival_radius:
                self.near_since = t if near_since is None else near_since
                if t-self.near_since >= .4-1e-9:
                    out["state"] = "arrived"
            return out
        if out["yaw_deg"] is None:
            out["state"] = "no_heading"
            return out
        desired = self._course_at(s)
        if preview_passage:
            desired = self.passage_exit_yaw
        elif at_junction:
            desired = self.junction_exit_yaw
        rad = math.radians(desired)
        direction = np.array([math.sin(rad), math.cos(rad)])
        turn = wrapped(desired - out["yaw_deg"])
        extra_preview = 0.
        if walking_velocity_xy is not None:
            forward_speed = max(0., float(walking_velocity_xy @ direction)/self.cell_width)
            extra_preview = min(.5*self.corridor, forward_speed*self.turn_preview_advance_seconds)
        self.active_turn = (None if preview_passage and self.junction_exit_yaw is None
                            else self._maneuver_at(s, previous_turn, speed, extra_preview))
        threshold = self.turn_back_exit_deg if last_back_sign is not None else self.turn_back_enter_deg
        facing_back = abs(turn) >= threshold
        # At a hairpin the smoothed course lies between the two real legs.
        # A person following either leg at the vertex still needs the route maneuver.
        corner = self.active_turn
        if (facing_back and corner is not None and abs(self.turn_angles[corner]) >= self.turn_back_enter_deg
                and abs(s - self.turn_vertices[corner]) <= self.corridor * .5):
            leg = self.turn_course_indices[corner]
            leg_errors = wrapped(self.course_yaw[leg:leg+2] - out["yaw_deg"])
            facing_back = np.min(np.abs(leg_errors)) > 55.
        if facing_back:
            kind = "reorient"
            # Near 180 degrees either side works. Retain the displayed side
            # across the +/-180 seam so tiny changes don't reverse the glyph.
            sign = last_back_sign if last_back_sign is not None and abs(turn) >= 165. else math.copysign(1., turn)
            self.turn_back_sign = sign
            display_turn = sign * abs(turn)
        elif self.active_turn is not None:
            kind = "bend"
            display_turn = float(self.turn_angles[self.active_turn])
        elif self._needs_side_correction(t, turn, previous_side):
            kind = "reorient"
            display_turn = turn
        else:
            kind = "straight"
            display_turn = 0.
        if kind == "straight":
            instruction = "straight"
        elif facing_back or abs(display_turn) >= 150.:
            instruction = "turn_around"
        else:
            instruction = "right" if display_turn > 0 else "left"
        # Keep true geometric bearings for map clients. A maneuver glyph has
        # its own angle (relative to the incoming aisle at a junction).
        out.update(state="guiding", route_direction_xy=direction.tolist(),
                   target_xy=((pos+self.lookahead*direction)*self.cell_width).tolist(),
                   target_yaw_deg=desired, turn_deg=turn, display_turn_deg=display_turn,
                   instruction=instruction, guidance_kind=kind)
        return out
