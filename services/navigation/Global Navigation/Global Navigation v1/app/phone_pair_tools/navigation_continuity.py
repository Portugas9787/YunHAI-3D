"""Route continuation and last-instruction display, separate from localization."""
from collections import deque
import copy
import math

import numpy as np

from .route_guidance import RouteGuidance, bearing, wrapped

_DEFAULT_CONTROLLER_XY = object()


class NavigationContinuity:
    # Display-policy bounds, in source seconds; not measured localization
    # accuracy or a claim about free floor area. Continued output never renews
    # these deadlines. Road uncertainty after expiry may HOLD the last cue,
    # but cannot keep advancing route progress or claim a new route match.
    road_hold_seconds = 1.5
    heading_hold_seconds = .75
    missing_hold_seconds = .3
    max_sample_gap_seconds = .25
    longer_route_confirmation_seconds = .65
    costlier_reversal_confirmation_seconds = 1.05

    def __init__(self, *, cell_width, max_position_step):
        if not all(math.isfinite(x) and x > 0 for x in (cell_width, max_position_step)):
            raise ValueError('Positive finite map distances are required.')
        self.max_position_step = float(max_position_step)
        self.cell_width = float(cell_width)
        self.changed_route = None
        self.last_time = None
        self.last_confirmed_time = None
        self.last_xy = self.last_xy_time = None
        self.last_controller_xy = None
        self.controller = self.saved_guide = self.saved_plan = None
        self.route_visible = False
        self.revision = 0
        self.hold_allowed = False
        self.current_direction = None
        self.held_snapshot = self.last_held_display = None
        self.retain_for_recovery = False
        self.pending_detour = None
        self.announced_turn = None
        self.recent_positions = deque(maxlen=64)

    @staticmethod
    def _vector(value, *, heading=False):
        try:
            result = np.asarray(value, dtype=float)
            if result.shape != (2,) or not np.isfinite(result).all():
                return None
            if heading and np.linalg.norm(result) < math.sin(math.radians(10)):
                return None
            return result
        except (TypeError, ValueError):
            return None

    def _publish(self, plan):
        self.revision += 1
        self.changed_route = dict(copy.deepcopy(plan), revision=self.revision)
        self.route_visible = bool(plan['reachable'])

    def _remember(self, guide, plan, confirmed_time):
        anchor = self.last_xy.copy() if self.last_xy is not None else None
        self.held_snapshot = dict(guide=copy.deepcopy(guide), plan=copy.deepcopy(plan),
                                  time=confirmed_time, anchor=anchor)
        self.last_held_display = copy.deepcopy(guide)

    def _retain_announced_maneuver(self, cue):
        previous = self.saved_guide
        if (cue.get('guidance_kind') == 'bend' and previous is not None
                and (previous.get('guidance_kind'), previous.get('instruction')) !=
                    ('bend', cue.get('instruction'))):
            return dict(previous, progress_fraction=None, distance_cells=None, target_xy=None)
        return cue

    def _observe_position(self, t, position, sample_gap):
        history = self.recent_positions
        if sample_gap or (history and position is not None
                           and (t-history[-1][0] > self.max_sample_gap_seconds
                                or np.linalg.norm(position-history[-1][1]) > self.max_position_step+.25*self.cell_width)):
            history.clear()
            self.announced_turn = None
        if position is not None:
            history.append((t, position))
        while len(history) > 1 and t-history[1][0] >= .65:
            history.popleft()

    @staticmethod
    def _uses_turn_exit(plan, point, direction, width):
        parts = plan.get('navigation_path_segments_relative_xy') or [plan.get('path_relative_xy', [])]
        # Test the downstream leg, away from the small offsets at the join.
        target = point+.65*width*direction
        for part in parts:
            if len(part) < 2:
                continue
            path = np.asarray(part)
            steps = np.diff(path, axis=0)
            lengths = np.linalg.norm(steps, axis=1)
            aligned = steps @ direction >= .75*lengths
            valid = aligned & (lengths > 1e-8)
            bases, steps, lengths = path[:-1][valid], steps[valid], lengths[valid]
            offsets = target-bases
            along = np.clip(np.sum(offsets*steps, axis=1)/(lengths*lengths), 0., 1.)
            if np.any(np.linalg.norm(offsets-along[:, None]*steps, axis=1) <= .75*width):
                return True
        return False

    def _stable_bend(self, cue, plan=None, controller=None):
        """Preserve a confirmed physical turn through small changes in route shape."""
        if not self.recent_positions:
            return cue
        _, position = self.recent_positions[-1]
        width = RouteGuidance.corridor*self.cell_width
        announced = self.announced_turn
        if announced is not None:
            point, incoming, outgoing, instruction, angle = announced
            offset = position-point
            ahead, inbound = float(offset @ outgoing), float(offset @ incoming)
            entry_distance = np.linalg.norm(offset-min(0., inbound)*incoming)
            exit_distance = np.linalg.norm(offset-max(0., ahead)*outgoing)
            motion = position-self.recent_positions[0][1]
            moved = float(np.linalg.norm(motion))
            advance, approach = float(motion @ outgoing), float(motion @ incoming)
            facing_exit = False
            if self.current_direction is not None:
                heading = self.current_direction/np.linalg.norm(self.current_direction)
                facing_exit = heading @ outgoing >= .92 and heading @ (outgoing-incoming) >= .22
            following_exit = (moved >= 1.25*self.cell_width and advance >= .82*moved
                              and approach <= .72*moved)
            # A rounded corner can be entered diagonally. Near its mapped
            # vertex, require both translation toward the exit and a matching
            # heading before clearing the instruction.
            rounded_exit = (facing_exit and ahead >= -.4*self.cell_width
                            and moved >= 1.25*self.cell_width and advance >= .75*moved
                            and np.linalg.norm(offset) <= .55*width)
            passed = ((ahead >= 2*self.cell_width and exit_distance <= .55*width)
                      or (following_exit and np.linalg.norm(offset) <= width)
                      or rounded_exit)
            incompatible = plan is not None and plan.get('reachable') and not self._uses_turn_exit(plan, point, outgoing, width)
            if passed or incompatible or min(entry_distance, exit_distance) > width:
                self.announced_turn = None
            else:
                if self.current_direction is not None:
                    yaw = bearing(self.current_direction)
                    if all(abs(wrapped(bearing(leg)-yaw)) >= RouteGuidance.turn_back_enter_deg
                           for leg in (incoming, outgoing)):
                        return cue
                return dict(cue, guidance_kind='bend', instruction=instruction, display_turn_deg=angle)

        if controller is not None and cue.get('guidance_kind') == 'bend':
            geometry = controller.junction_geometry()
            if geometry is not None:
                self.announced_turn = (*geometry, cue['instruction'], cue['display_turn_deg'])
        return cue

    def _clear(self, *, forget_instruction=True):
        self.controller = self.saved_guide = self.saved_plan = None
        self.last_confirmed_time = None
        self.last_xy = self.last_xy_time = None
        self.last_controller_xy = None
        self.pending_detour = None
        if forget_instruction:
            self.held_snapshot = self.last_held_display = None
            self.announced_turn = None
        if self.route_visible:
            self._publish(dict(reachable=False, path_relative_xy=[], reason='continuation_unavailable'))

    def _unavailable(self, raw, reason, age=None):
        if self.hold_allowed and reason != 'invalid_position' and self.held_snapshot is not None:
            return self._hold_last(raw, reason)
        # Tracking loss hides the cue, but a recovered position can reuse it.
        # A goal change, hard route failure, or invalid state forgets it entirely.
        preserve = self.retain_for_recovery and raw.get('state') in ('lost', 'heading_only', 'no_heading')
        self._clear(forget_instruction=not preserve)
        guide = copy.deepcopy(raw)
        guide.update(instruction=None, display_turn_deg=None, turn_deg=None)
        return dict(mode='unavailable', raw_state=raw.get('state'), age_s=age,
                    guide=guide, reason=reason, heading_source=None, route_revision=self.revision)

    def _hold_last(self, raw, reason):
        """Keep a labelled old instruction; do not project a new route position."""
        snapshot = self.held_snapshot
        guide = copy.deepcopy(snapshot['guide'])
        previous = self.last_held_display
        direction = self.current_direction
        target = guide.get('target_yaw_deg')
        if direction is not None and isinstance(target, (int, float)) and math.isfinite(target):
            yaw = bearing(direction)
            turn = wrapped(target-yaw)
            initial = guide.get('initial_delta_deg')
            if initial is not None and guide.get('yaw_deg') is not None:
                initial = wrapped(initial + wrapped(yaw-guide['yaw_deg']))
            guide.update(yaw_deg=yaw, initial_delta_deg=initial, turn_deg=turn)
            if abs(turn) >= RouteGuidance.turn_back_enter_deg:
                display_turn = turn
                if previous.get('instruction') == 'turn_around' and abs(turn) >= 165.:
                    display_turn = math.copysign(abs(turn), previous['display_turn_deg'])
                guide.update(instruction='turn_around', guidance_kind='reorient', display_turn_deg=display_turn)
            elif abs(turn) > RouteGuidance.side_look_enter_deg:
                guide.update(instruction='right' if turn > 0 else 'left',
                             guidance_kind='reorient', display_turn_deg=turn)
            elif guide.get('guidance_kind') != 'bend':
                guide.update(instruction='straight', guidance_kind='straight', display_turn_deg=0.)
        else:
            guide = copy.deepcopy(previous)
        guide = self._stable_bend(guide)
        # The old route and cue remain visible, but no stale progress/target
        # is exported as if it were newly computed from the current position.
        guide.update(progress_fraction=None, distance_cells=None, target_xy=None)
        self.last_held_display = copy.deepcopy(guide)
        if not self.route_visible:
            self._publish(dict(snapshot['plan'], held_resume=True))
        return dict(mode='held', raw_state=raw.get('state'),
                    age_s=self.last_time-snapshot['time'], guide=guide,
                    reason='last_valid_instruction', source_failure=reason,
                    heading_source='current' if direction is not None else 'previous',
                    route_revision=self.revision)

    @staticmethod
    def _route_tokens(plan):
        return tuple(plan.get('navigation_route_tokens') or plan.get('directed_channel_ids')
                     or plan.get('chosen_edges') or ())

    def _check_longer_route(self, t, raw, plan, position, controller_position, direction):
        """Suppress a brief detour while the displayed route still has a usable cue."""
        previous = self.saved_plan or {}
        old_cost, new_cost = previous.get('cost'), plan.get('cost')
        if (self.controller is None or not self.route_visible or self.last_confirmed_time is None
                or t-self.last_confirmed_time > self.road_hold_seconds
                or previous.get('goal_node_id') != plan.get('goal_node_id')
                or previous.get('guidance_frame_id') != plan.get('guidance_frame_id')
                or not all(isinstance(cost, (int, float)) and math.isfinite(cost) for cost in (old_cost, new_cost))
                or new_cost-old_cost <= max(.25*old_cost, 4*self.cell_width)):
            return None
        old_tokens, tokens = self._route_tokens(previous), self._route_tokens(plan)
        if not old_tokens or not tokens or old_tokens[-len(tokens):] == tokens:
            return None
        first = t
        if self.pending_detour:
            previous_tokens, since = self.pending_detour
            if since is not None and previous_tokens[-len(tokens):] == tokens:
                first = since
        cue = self.controller.update(t, controller_position, direction)
        if cue['state'] != 'guiding' or cue.get('distance_cells', math.inf) > .75*self.controller.corridor:
            return None
        # A nearby, usable route disagrees with a newly matched longer reversal.
        # Give that opposing road match more time to establish itself.
        opposite = raw.get('instruction') == 'turn_around' and cue.get('instruction') != 'turn_around'
        confirmation = (self.costlier_reversal_confirmation_seconds if opposite
                        else self.longer_route_confirmation_seconds)
        if t-first >= confirmation-1e-9:
            return None
        cue = self._stable_bend(self._retain_announced_maneuver(cue))
        self.pending_detour = (tokens, first)
        self.last_xy, self.last_xy_time = position.copy(), t
        self.last_controller_xy = controller_position.copy()
        cue.update(progress_fraction=None, distance_cells=None, target_xy=None)
        self.saved_guide = copy.deepcopy(cue)
        self._remember(cue, previous, self.last_confirmed_time)
        return dict(mode='continued', raw_state=raw['state'], age_s=t-self.last_confirmed_time,
                    guide=cue, reason='checking_longer_route', heading_source='current',
                    route_revision=self.revision)

    def update(self, time_s, raw, xy, forward, *, plan, route_controller=None,
               plan_changed=False, controller_xy=_DEFAULT_CONTROLLER_XY):
        self.changed_route = None
        t = float(time_s)
        if not math.isfinite(t) or (self.last_time is not None and t < self.last_time):
            self._clear()
            raise ValueError('Source timestamps must be finite and monotonic.')
        sample_gap = self.last_time is not None and t-self.last_time > self.max_sample_gap_seconds + 1e-9
        self.last_time = t
        position = self._vector(xy)
        # A reviewed road alias may use a separate navigation coordinate. Raw
        # measurements still determine jumps, validity and arrival; this value
        # is only for the copied bearing controller and is never a measured pose.
        controller_position = (position if controller_xy is _DEFAULT_CONTROLLER_XY
                               else self._vector(controller_xy))
        direction = self._vector(forward, heading=True)
        state = raw.get('state')
        reachable = bool(plan and plan.get('reachable'))
        self.current_direction = direction
        self._observe_position(t, position, sample_gap)
        snapshot_plan = self.held_snapshot['plan'] if self.held_snapshot is not None else None
        if plan is not None and snapshot_plan is not None and plan.get('goal_node_id') != snapshot_plan.get('goal_node_id'):
            self.announced_turn = None
        anchor = self.held_snapshot['anchor'] if self.held_snapshot is not None else None
        max_hold_distance = max(4.5*self.cell_width, 2*self.max_position_step)
        near_held_anchor = (anchor is not None and position is not None
                            and np.linalg.norm(position-anchor) <= max_hold_distance)
        self.retain_for_recovery = plan is None or (
            snapshot_plan is not None and plan.get('goal_node_id') == snapshot_plan.get('goal_node_id')
            and (reachable or plan.get('reason') in ('off_network_start', 'ambiguous_start')))
        self.hold_allowed = (
            state in ('off_network', 'ambiguous', 'uncertain', 'guiding')
            and near_held_anchor and plan is not None
            and self.retain_for_recovery)

        # Completion comes from measured positions in GlobalGuidance. Once
        # latched it persists even if tracking drops during the remaining video.
        if state in ('arrived', 'arrived_vicinity'):
            self._clear()
            return dict(mode='confirmed', raw_state=state, age_s=0., guide=copy.deepcopy(raw),
                        reason=None, heading_source='current' if direction is not None else None,
                        route_revision=self.revision)
        if state == 'near_goal' and reachable and position is not None:
            if not self.route_visible or plan_changed or self.pending_detour is not None:
                self._publish(plan)
            self.pending_detour = None
            self.controller = self.saved_guide = self.saved_plan = None
            self.last_confirmed_time = None
            self.held_snapshot = self.last_held_display = None
            return dict(mode='confirmed', raw_state=state, age_s=0., guide=copy.deepcopy(raw),
                        reason=None, heading_source='current' if direction is not None else None,
                        route_revision=self.revision)

        if (state == 'guiding' and raw.get('instruction') is not None and reachable
                and position is not None and direction is not None and route_controller is not None):
            if controller_position is None:
                return self._unavailable(raw, 'unmapped_controller_position')
            step = np.linalg.norm(position-self.last_xy) if self.last_xy is not None else 0.
            if not sample_gap and step <= self.max_position_step + .25*self.cell_width:
                # Small relocalization corrections can coincide with a worse
                # road match. Confirm that detour before it replaces a usable cue.
                pending = self._check_longer_route(t, raw, plan, position, controller_position, direction)
                if pending is not None:
                    return pending
            strict_jump = self.last_xy is not None and (sample_gap or step > self.max_position_step + 1e-12)
            if strict_jump:
                # Keep the new strict result visible, but one discontinuous
                # measurement cannot seed fallback at a different location.
                # Another continuous strict match can confirm this new track.
                bend = self.announced_turn
                self._clear()
                self.announced_turn = bend
                raw = self._stable_bend(raw, plan, route_controller)
                self._publish(plan)
                self.last_xy, self.last_xy_time = position.copy(), t
                self.last_controller_xy = controller_position.copy()
                # This strict cue can be displayed again, while an independent
                # continuous match is still required to advance its route.
                self.saved_guide, self.saved_plan = copy.deepcopy(raw), copy.deepcopy(plan)
                self.last_confirmed_time = t
                self._remember(raw, plan, t)
                return dict(mode='confirmed', raw_state=state, age_s=0., guide=copy.deepcopy(raw),
                            reason='awaiting_continuous_match', heading_source='current',
                            route_revision=self.revision)
            changed_goal = self.saved_plan is not None and self.saved_plan.get('goal_node_id') != plan.get('goal_node_id')
            checked_detour = self.pending_detour is not None
            self.pending_detour = None
            raw = self._stable_bend(raw, plan, route_controller)
            if not self.route_visible or plan_changed or changed_goal or checked_detour:
                self._publish(plan)
            # The strict controller must not be mutated by continuation frames.
            self.controller = copy.deepcopy(route_controller)
            self.saved_plan = copy.deepcopy(plan)
            self.saved_guide = copy.deepcopy(raw)
            self.last_confirmed_time = self.last_xy_time = t
            self.last_xy = position.copy()
            self.last_controller_xy = controller_position.copy()
            self._remember(raw, plan, t)
            return dict(mode='confirmed', raw_state=state, age_s=0., guide=copy.deepcopy(raw),
                        reason=None, heading_source='current', route_revision=self.revision)

        if self.pending_detour:
            # A lost match breaks confirmation but the displayed route still
            # needs to catch up with any planner change that was withheld.
            self.pending_detour = (self.pending_detour[0], None)
        if self.controller is None or self.last_confirmed_time is None:
            return self._unavailable(raw, 'no_confirmed_instruction')
        age = t-self.last_confirmed_time
        if sample_gap:
            return self._unavailable(raw, 'sample_gap', age)
        if xy is not None and position is None:
            return self._unavailable(raw, 'invalid_position', age)
        if plan is not None and plan.get('goal_node_id') != self.saved_plan.get('goal_node_id'):
            return self._unavailable(raw, 'goal_changed', age)
        # Only start-association uncertainty may retain an existing route.
        # Known disconnection, invalid topology, or another hard failure clears it.
        if plan is not None and not reachable and plan.get('reason') not in ('off_network_start', 'ambiguous_start'):
            return self._unavailable(raw, 'hard_route_failure', age)
        if state not in ('off_network', 'ambiguous', 'heading_only', 'lost', 'no_heading'):
            return self._unavailable(raw, 'hard_guidance_failure', age)
        if state in ('off_network', 'ambiguous') and (plan is None or plan.get('reason') not in ('off_network_start', 'ambiguous_start')):
            return self._unavailable(raw, 'unsupported_route_failure', age)

        if position is not None:
            if (self.last_xy is None or self.last_xy_time is None
                    or t-self.last_xy_time > self.max_sample_gap_seconds + 1e-9
                    or np.linalg.norm(position-self.last_xy) > self.max_position_step + 1e-12):
                return self._unavailable(raw, 'position_jump_or_gap', age)
            self.last_xy, self.last_xy_time = position.copy(), t
            if controller_position is None:
                return self._unavailable(raw, 'unmapped_controller_position', age)
            # Position can remain valid while heading is briefly missing. Keep
            # its corresponding private location for the next heading-only cue.
            self.last_controller_xy = controller_position.copy()
        limit = (self.road_hold_seconds if position is not None and direction is not None
                 else self.heading_hold_seconds if direction is not None else self.missing_hold_seconds)
        if age > limit + 1e-9:
            return self._unavailable(raw, 'expired', age)

        if direction is not None:
            # With heading only, this private controller uses the last measured
            # location solely to turn the stored route relative to the new gaze.
            # It never exports that old location as a measured position.
            sample_xy = controller_position if position is not None else self.last_controller_xy
            if sample_xy is None:
                return self._unavailable(raw, 'unmapped_controller_position', age)
            result = self.controller.update(t, sample_xy, direction)
            if result.get('state') != 'guiding':
                return self._unavailable(raw, 'previous_route_conflict', age)
            result = self._retain_announced_maneuver(result)
            if position is not None:
                self.last_controller_xy = controller_position.copy()
        else:
            result = copy.deepcopy(self.saved_guide)
        result = self._stable_bend(result, plan)
        result = copy.deepcopy(result)
        if position is None:
            result.update(progress_fraction=None, distance_cells=None)
        # A subsequent very brief heading loss holds the most recently shown
        # relative cue, without renewing the last strict confirmation time.
        self.saved_guide = copy.deepcopy(result)
        self._remember(result, self.saved_plan, self.last_confirmed_time)
        return dict(mode='continued', raw_state=state, age_s=age, guide=result,
                    reason='previous_confirmed_route', heading_source='current' if direction is not None else 'previous',
                    route_revision=self.revision)
