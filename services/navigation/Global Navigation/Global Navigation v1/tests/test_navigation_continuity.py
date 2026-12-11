import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from phone_pair_tools.navigation_continuity import NavigationContinuity
from phone_pair_tools.route_guidance import RouteGuidance


class NavigationContinuityTests(unittest.TestCase):
    def seed(self):
        plan = dict(reachable=True, reason='ok', path_relative_xy=[[0., 0.], [0., 100.]],
                    chosen_edges=['a'], goal_node_id='B')
        controller = RouteGuidance(dict(plan, cell_width_new_map_units=1.))
        raw = controller.update(0., [0., 0.], [0., 1.])
        continuity = NavigationContinuity(cell_width=1., max_position_step=2.)
        result = continuity.update(0., raw, [0., 0.], [0., 1.], plan=plan,
                                   route_controller=controller, plan_changed=True)
        self.assertEqual(result['mode'], 'confirmed')
        return continuity, raw, plan, controller

    def failure(self, reason='off_network_start'):
        return dict(reachable=False, reason=reason, path_relative_xy=[], chosen_edges=[], goal_node_id='B')

    def test_replan_keeps_announced_bend_until_walker_enters_the_exit(self):
        c = NavigationContinuity(cell_width=1., max_position_step=2.)
        def sample(t, position, facing, path):
            plan = dict(reachable=True, reason='ok', path_relative_xy=path, goal_node_id='B')
            controller = RouteGuidance(dict(plan, cell_width_new_map_units=1.))
            cue = controller.update(t, position, facing)
            return c.update(t, cue, position, facing, plan=plan, route_controller=controller,
                            plan_changed=True)['guide']
        before = [[0., 0.], [0., 8.], [20., 8.]]
        after = [[0., 6.], [4., 8.], [20., 8.]]
        self.assertEqual(sample(0., [0., 5.], [0., 1.], before)['guidance_kind'], 'bend')
        self.assertEqual(sample(.2, [0., 6.], [0., 1.], after)['instruction'], 'right')
        self.assertEqual(sample(.4, [0., 7.], [1., 0.], after)['guidance_kind'], 'bend')
        sample(.6, [1., 8.], [1., 0.], after)
        self.assertEqual(sample(.8, [2.5, 8.], [1., 0.], after)['instruction'], 'straight')

    def test_incompatible_replan_replaces_previously_announced_turn(self):
        c = NavigationContinuity(cell_width=1., max_position_step=2.)
        for t, label, route in ((0., 'right', [[0., 0.], [0., 8.], [23., 8.]]),
                                (.2, 'left', [[0., 4.], [0., 8.], [-23., 8.]])):
            plan = dict(reachable=True, reason='ok', path_relative_xy=route, goal_node_id='B')
            controller = RouteGuidance(dict(plan, cell_width_new_map_units=1.))
            cue = controller.update(t, [0., 5.], [0., 1.])
            out = c.update(t, cue, [0., 5.], [0., 1.], plan=plan,
                           route_controller=controller, plan_changed=True)
            self.assertEqual(out['guide']['instruction'], label)

    def test_rounded_exit_clears_bend_when_walking_and_heading_agree(self):
        c = NavigationContinuity(cell_width=1., max_position_step=2.)
        original = [[0., 0.], [0., 8.], [18., 12.]]
        for t, position, heading, path, expected in (
                (0., [0., 5.], [0., 1.], original, 'right'),
                (.2, [.7, 6.1], [1., .2], original, 'right'),
                (.4, [1.65, 7.22], [1., .2], [[1.65, 7.22], [18., 12.]], 'straight')):
            plan = dict(reachable=True, reason='ok', path_relative_xy=path, goal_node_id='B')
            controller = RouteGuidance(dict(plan, cell_width_new_map_units=1.))
            cue = controller.update(t, position, heading)
            result = c.update(t, cue, position, heading, plan=plan, route_controller=controller,
                              plan_changed=True)
            self.assertEqual(result['guide']['instruction'], expected)

    def test_first_failure_has_no_instruction_or_route_to_continue(self):
        c = NavigationContinuity(cell_width=1., max_position_step=2.)
        out = c.update(0., {'state': 'off_network'}, [0., 0.], [0., 1.], plan=self.failure())
        self.assertEqual(out['mode'], 'unavailable')
        self.assertIsNone(out['guide'].get('instruction'))

    def test_short_road_failure_continues_route_with_current_heading_and_raw_unchanged(self):
        c, raw, plan, controller = self.seed()
        bad = {'state': 'off_network', 'instruction': None}
        before = copy.deepcopy(bad)
        out = c.update(.1, bad, [.1, .1], [1., 0.], plan=self.failure())
        self.assertEqual(out['mode'], 'continued')
        self.assertEqual(out['raw_state'], 'off_network')
        self.assertEqual(out['guide']['instruction'], 'left')
        self.assertAlmostEqual(out['guide']['display_turn_deg'], -90.)
        self.assertEqual(bad, before)
        self.assertEqual(controller.last_time, 0.)
        self.assertIsNone(c.changed_route)

    def test_road_expiry_holds_instruction_without_advancing_progress(self):
        c, *_ = self.seed()
        for i in range(1, 16):
            out = c.update(i / 10, {'state': 'off_network'}, [0., i / 10], [0., 1.], plan=self.failure())
            self.assertEqual(out['mode'], 'continued')
        out = c.update(1.51, {'state': 'off_network'}, [0., 1.51], [0., 1.], plan=self.failure())
        self.assertEqual(out['mode'], 'held')
        self.assertIsNone(c.changed_route)
        self.assertEqual(out['guide']['instruction'], 'straight')
        self.assertIsNone(out['guide']['progress_fraction'])
        self.assertIsNone(out['guide']['target_xy'])
        self.assertAlmostEqual(out['age_s'], 1.51)

    def test_heading_only_uses_new_heading_but_never_synthesizes_position_or_progress(self):
        c, *_ = self.seed()
        for i in range(1, 8):
            out = c.update(i / 10, {'state': 'heading_only'}, None, [0., -1.], plan=None)
            self.assertEqual(out['mode'], 'continued')
            self.assertEqual(out['guide']['instruction'], 'turn_around')
            self.assertIsNone(out['guide']['progress_fraction'])
            self.assertIsNone(out['guide']['distance_cells'])
            self.assertNotIn('xy', out)
        self.assertEqual(c.update(.76, {'state': 'heading_only'}, None, [0., -1.], plan=None)['mode'], 'unavailable')

    def test_total_loss_has_short_hold_then_expires(self):
        c, raw, *_ = self.seed()
        out = c.update(.1, {'state': 'lost'}, None, None, plan=None)
        self.assertEqual(out['mode'], 'continued')
        self.assertEqual(out['guide']['instruction'], raw['instruction'])
        self.assertEqual(out['heading_source'], 'previous')
        self.assertEqual(c.update(.31, {'state': 'lost'}, None, None, plan=None)['mode'], 'unavailable')

    def test_brief_heading_loss_holds_most_recent_display_without_renewing_age(self):
        c, *_ = self.seed()
        turned = c.update(.1, {'state': 'heading_only'}, None, [1., 0.], plan=None)
        self.assertEqual(turned['guide']['instruction'], 'left')
        held = c.update(.2, {'state': 'lost'}, None, None, plan=None)
        self.assertEqual(held['guide']['instruction'], 'left')
        self.assertEqual(held['guide']['display_turn_deg'], -90.)
        self.assertEqual(held['age_s'], .2)

    def test_hard_failure_and_changed_goal_clear_but_jump_only_holds_instruction(self):
        for reason in ('disconnected', 'empty_network', 'unknown_goal_node'):
            with self.subTest(reason=reason):
                c, *_ = self.seed()
                out = c.update(.1, {'state': 'no_path'}, [.1, .1], [0., 1.], plan=self.failure(reason))
                self.assertEqual(out['mode'], 'unavailable')
                self.assertFalse(c.changed_route['reachable'])
        c, *_ = self.seed()
        other = dict(self.failure(), goal_node_id='C')
        self.assertEqual(c.update(.1, {'state': 'off_network'}, [0., .1], [0., 1.], plan=other)['mode'], 'unavailable')
        c, *_ = self.seed()
        out = c.update(.1, {'state': 'off_network'}, [3., 0.], [0., 1.], plan=self.failure())
        self.assertEqual(out['mode'], 'held')
        self.assertIsNone(out['guide']['progress_fraction'])

    def test_long_road_failure_keeps_last_instruction_and_original_age(self):
        c, *_ = self.seed()
        c.update(2., {'state': 'off_network'}, [0., .1], [0., 1.], plan=self.failure())
        out = c.update(20., {'state': 'off_network'}, [0., .1], [0., 1.], plan=self.failure())
        self.assertEqual(out['mode'], 'held')
        self.assertEqual(out['age_s'], 20.)

    def test_single_strict_position_jump_can_hold_but_not_advance_route(self):
        c, *_ = self.seed()
        plan = dict(reachable=True, reason='ok', path_relative_xy=[[0., 10.], [0., 100.]], goal_node_id='B')
        controller = RouteGuidance(dict(plan, cell_width_new_map_units=1.))
        raw = controller.update(.1, [0., 10.], [0., 1.])
        out = c.update(.1, raw, [0., 10.], [0., 1.], plan=plan, route_controller=controller)
        self.assertEqual(out['mode'], 'confirmed')
        out = c.update(.2, {'state': 'off_network'}, [0., 10.1], [0., 1.], plan=self.failure())
        self.assertEqual(out['mode'], 'held')
        self.assertIsNone(out['guide']['progress_fraction'])

    def test_uncertain_holds_and_current_heading_rotates_the_stored_direction(self):
        c, _, plan, _ = self.seed()
        raw = {'state': 'uncertain', 'instruction': None}
        before = copy.deepcopy(raw)
        for t, heading, instruction, angle in ((.1, [1., 0.], 'left', -90.),
                                               (.2, [-1., 0.], 'right', 90.),
                                               (5., [0., -1.], 'turn_around', -180.),
                                               (6., [.707, .707], 'straight', 0.)):
            out = c.update(t, raw, [0., .1], heading, plan=plan)
            self.assertEqual(out['mode'], 'held')
            self.assertEqual(out['guide']['instruction'], instruction)
            self.assertAlmostEqual(out['guide']['display_turn_deg'], angle)
            self.assertEqual(out['heading_source'], 'current')
            self.assertIsNone(out['guide']['progress_fraction'])
        self.assertEqual(raw, before)

    def test_held_instruction_is_replaced_by_new_confirmed_route(self):
        c, _, plan, _ = self.seed()
        c.update(.1, {'state': 'uncertain'}, [0., 0.], [0., 1.], plan=plan)
        new_plan = dict(plan, path_relative_xy=[[0., 0.], [100., 0.]])
        controller = RouteGuidance(dict(new_plan, cell_width_new_map_units=1.))
        raw = controller.update(.2, [0., 0.], [0., 1.])
        out = c.update(.2, raw, [0., 0.], [0., 1.], plan=new_plan,
                       route_controller=controller, plan_changed=True)
        self.assertEqual(out['mode'], 'confirmed')
        self.assertEqual(out['guide']['instruction'], 'right')
        self.assertEqual(c.changed_route['path_relative_xy'], new_plan['path_relative_xy'])
        out = c.update(.3, {'state': 'uncertain'}, [0., 0.], [0., 1.], plan=new_plan)
        self.assertEqual(out['mode'], 'held')
        self.assertEqual(out['guide']['instruction'], 'right')

    def test_hard_failure_during_hold_clears_it_permanently(self):
        c, _, plan, _ = self.seed()
        c.update(.1, {'state': 'uncertain'}, [0., 0.], [0., 1.], plan=plan)
        out = c.update(.2, {'state': 'no_path'}, [0., 0.], [0., 1.], plan=self.failure('disconnected'))
        self.assertEqual(out['mode'], 'unavailable')
        self.assertFalse(c.changed_route['reachable'])
        out = c.update(.3, {'state': 'uncertain'}, [0., 0.], [0., 1.], plan=plan)
        self.assertEqual(out['mode'], 'unavailable')
        self.assertIsNone(out['guide'].get('instruction'))

    def test_hold_preserves_last_shown_heading_when_heading_disappears(self):
        c, _, plan, _ = self.seed()
        c.update(.1, {'state': 'uncertain'}, [0., 0.], [1., 0.], plan=plan)
        out = c.update(.2, {'state': 'uncertain'}, [0., 0.], None, plan=plan)
        self.assertEqual(out['guide']['instruction'], 'left')
        self.assertEqual(out['guide']['display_turn_deg'], -90.)
        self.assertEqual(out['heading_source'], 'previous')
        self.assertEqual(out['age_s'], .2)

    def test_held_turnaround_keeps_side_across_180_degree_seam(self):
        c, _, plan, _ = self.seed()
        first = c.update(.1, {'state': 'uncertain'}, [0., 0.], [.01, -1.], plan=plan)
        second = c.update(.2, {'state': 'uncertain'}, [0., 0.], [-.01, -1.], plan=plan)
        self.assertEqual(second['guide']['instruction'], 'turn_around')
        self.assertGreater(first['guide']['display_turn_deg'] * second['guide']['display_turn_deg'], 0.)

    def test_recovered_position_can_hold_after_tracking_loss(self):
        c, _, plan, _ = self.seed()
        out = c.update(2., {'state': 'lost'}, None, None, plan=plan)
        self.assertEqual(out['mode'], 'unavailable')
        self.assertFalse(c.changed_route['reachable'])
        out = c.update(3., {'state': 'off_network'}, [0., 1.], [1., 0.], plan=self.failure())
        self.assertEqual(out['mode'], 'held')
        self.assertEqual(out['guide']['instruction'], 'left')
        self.assertEqual(out['age_s'], 3.)
        self.assertTrue(c.changed_route['reachable'])
        self.assertTrue(c.changed_route['held_resume'])
        self.assertIsNone(out['guide']['progress_fraction'])

    def test_cannot_resume_old_direction_at_distant_recovery(self):
        c, _, plan, _ = self.seed()
        c.update(1., {'state': 'lost'}, None, None, plan=plan)
        out = c.update(2., {'state': 'off_network'}, [6., 0.], [1., 0.], plan=self.failure())
        self.assertEqual(out['mode'], 'unavailable')
        self.assertIsNone(out['guide'].get('instruction'))

    def test_uncertain_start_does_not_announce_a_new_bend(self):
        c, _, plan, _ = self.seed()
        original = c.saved_guide
        c.controller.update = lambda *args: dict(original, guidance_kind='bend',
                                                  instruction='left', display_turn_deg=-80.)
        out = c.update(.1, {'state': 'off_network'}, [0., .1], [0., 1.], plan=self.failure())
        self.assertEqual(out['mode'], 'continued')
        self.assertEqual(out['guide']['instruction'], 'straight')

    def test_arrival_clears_previous_instruction(self):
        c, _, plan, _ = self.seed()
        c.update(.1, {'state': 'arrived'}, [0., 100.], [0., 1.], plan=plan)
        out = c.update(.2, {'state': 'uncertain'}, [0., 100.], [0., 1.], plan=plan)
        self.assertEqual(out['mode'], 'unavailable')

    def test_next_continuous_strict_match_can_seed_after_jump(self):
        c, *_ = self.seed()
        plan = dict(reachable=True, reason='ok', path_relative_xy=[[0., 10.], [0., 100.]], goal_node_id='B')
        controller = RouteGuidance(dict(plan, cell_width_new_map_units=1.))
        for t, y in ((.1, 10.), (.2, 10.1)):
            raw = controller.update(t, [0., y], [0., 1.])
            c.update(t, raw, [0., y], [0., 1.], plan=plan, route_controller=controller)
        out = c.update(.3, {'state': 'off_network'}, [0., 10.2], [0., 1.], plan=self.failure())
        self.assertEqual(out['mode'], 'continued')
        self.assertAlmostEqual(out['age_s'], .1)

    def test_invalid_time_and_input_do_not_leave_stale_instruction(self):
        c, *_ = self.seed()
        with self.assertRaises(ValueError):
            c.update(-1., {'state': 'lost'}, None, None, plan=None)
        with self.assertRaises(ValueError):
            c.update(float('nan'), {'state': 'lost'}, None, None, plan=None)
        self.assertEqual(c.update(.1, {'state': 'off_network'}, [float('nan'), 0.], [0., 1.], plan=self.failure())['mode'], 'unavailable')

    def test_route_and_guide_are_not_aliased_to_mutable_caller_state(self):
        c, raw, plan, controller = self.seed()
        plan['path_relative_xy'][1][1] = -100.
        raw['instruction'] = 'right'
        controller.points[:] = 999.
        out = c.update(.1, {'state': 'off_network'}, [0., .1], [0., 1.], plan=self.failure())
        self.assertEqual(out['guide']['instruction'], 'straight')

    def test_brief_costlier_branch_does_not_replace_a_usable_short_route(self):
        c, cue, plan, controller = self.seed()
        c.update(.05, cue, [0., 0.], [0., 1.], plan=dict(plan, cost=100.),
                 route_controller=controller, plan_changed=True)
        revision = c.revision
        longer = dict(plan, chosen_edges=['detour'], cost=170.)
        for t in (.1, .3, .5):
            out = c.update(t, cue, [0., t], [0., 1.], plan=longer,
                           route_controller=controller, plan_changed=True)
            self.assertEqual(out['mode'], 'continued')
            self.assertEqual(out['reason'], 'checking_longer_route')
            self.assertEqual(out['route_revision'], revision)
            self.assertIsNone(c.changed_route)
        out = c.update(.6, cue, [0., .6], [0., 1.], plan=dict(plan, cost=96.),
                       route_controller=controller)
        self.assertEqual(out['mode'], 'confirmed')
        self.assertEqual(c.changed_route['cost'], 96.)

    def test_persistent_detour_replaces_old_route_even_without_new_plan_event(self):
        c, cue, plan, controller = self.seed()
        c.update(.05, cue, [0., 0.], [0., 1.], plan=dict(plan, cost=100.),
                 route_controller=controller, plan_changed=True)
        longer = dict(plan, chosen_edges=['detour'], cost=170.)
        for t in (.1, .3, .5, .7):
            out = c.update(t, cue, [0., t], [0., 1.], plan=longer, route_controller=controller)
            self.assertEqual(out['mode'], 'continued')
        out = c.update(.8, cue, [0., .8], [0., 1.], plan=longer, route_controller=controller)
        self.assertEqual(out['mode'], 'confirmed')
        self.assertEqual(c.changed_route['chosen_edges'], ['detour'])

    def test_temporary_costlier_reversal_requires_more_evidence(self):
        c, cue, plan, controller = self.seed()
        c.update(.05, cue, [0., 0.], [0., 1.], plan=dict(plan, cost=100.),
                 route_controller=controller, plan_changed=True)
        detour = dict(plan, chosen_edges=['detour'], cost=170.)
        reverse = dict(cue, instruction='turn_around', guidance_kind='reorient',
                       display_turn_deg=180.)
        for t in (.1,.3,.5,.7,.8,1.0):
            out = c.update(t, reverse, [0., t], [0., 1.], plan=detour,
                           route_controller=controller)
            self.assertEqual(out['mode'], 'continued')
            self.assertEqual(out['guide']['instruction'], 'straight')
        out = c.update(1.1, cue, [0., 1.1], [0., 1.], plan=dict(plan, cost=98.),
                       route_controller=controller)
        self.assertEqual(out['mode'], 'confirmed')
        self.assertEqual(c.changed_route['cost'], 98.)

    def test_longer_branch_after_position_correction_respects_jump_limit(self):
        for step, expected in ((2.1, 'continued'), (3., 'confirmed')):
            with self.subTest(step=step):
                c, cue, plan, controller = self.seed()
                c.update(.05, cue, [0., 0.], [0., 1.], plan=dict(plan, cost=100.),
                         route_controller=controller, plan_changed=True)
                longer = dict(plan, chosen_edges=['detour'], cost=170.)
                out = c.update(.10, cue, [0., step], [0., 1.], plan=longer,
                               route_controller=controller, plan_changed=True)
                self.assertEqual(out['mode'], expected)
                if expected == 'continued':
                    self.assertEqual(out['reason'], 'checking_longer_route')
                    self.assertIsNone(c.changed_route)
                else:
                    self.assertEqual(out['reason'], 'awaiting_continuous_match')
                    self.assertEqual(c.changed_route['chosen_edges'], ['detour'])


if __name__ == '__main__':
    unittest.main()
