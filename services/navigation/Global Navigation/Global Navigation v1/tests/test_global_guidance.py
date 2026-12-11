import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from phone_pair_tools.global_guidance import GlobalGuidance
from phone_pair_tools.global_graph import build_walked_graph


GRAPH = dict(default_goal_node_id='goal', cell_width_new_map_units=1.,
             nodes=[dict(id='goal', xy=[0., 100.])])


def route(path=None, edges=None):
    return dict(reachable=True, reason='ok', path_relative_xy=path or [[0.,0.],[0.,100.]],
                cost=100., chosen_edges=edges or ['a','b'])


class GlobalGuidanceTests(unittest.TestCase):
    def test_both_turns_are_announced_half_a_second_earlier_after_replans(self):
        for direction, sign in [('right', 1), ('left', -1)]:
            with self.subTest(direction=direction):
                guidance = GlobalGuidance(GRAPH)
                seen = []
                for tick in range(11):
                    t = tick / 10
                    y = 55. + 5.*t
                    path = [[0., y], [0., 80.], [50.*sign, 80.]]
                    plan = route(path, edges=[f'plan-{tick}'])
                    with patch('phone_pair_tools.global_guidance.plan_route', return_value=plan):
                        cue = guidance.update(t, [0., y], [0., 1.])
                    if cue['guidance_kind'] == 'bend':
                        seen.append((t, cue['instruction']))
                self.assertEqual(seen[0], (.5, direction))

    def test_stationary_start_uses_the_existing_turn_preview_range(self):
        guidance = GlobalGuidance(GRAPH)
        path = [[0., 57.5], [0., 80.], [50., 80.]]
        with patch('phone_pair_tools.global_guidance.plan_route', return_value=route(path)):
            for t in (0., .1, .2, .3, .4, .5):
                cue = guidance.update(t, [0., 57.5], [0., 1.])
                self.assertEqual(cue['instruction'], 'straight')

    def test_tiny_reversing_start_leg_does_not_become_a_turn(self):
        path = [[0., 0.], [.6, .2], [-2., .8], [-6., 2.4]]
        plan = dict(route(path), display_path_indices=[0, 1, 2, 3])
        with patch('phone_pair_tools.global_guidance.plan_route', return_value=plan):
            guide = GlobalGuidance(GRAPH)
            result = guide.update(0., [0., 0.], [-.93, .37])
        self.assertEqual(result['instruction'], 'straight')
        self.assertEqual(guide.changed_plan['path_relative_xy'], path)

    def test_longer_hairpin_stays_a_maneuver(self):
        path = [[0., 0.], [5., 0.], [0., 2.], [-12., 2.]]
        plan = dict(route(path), display_path_indices=[0, 1, 2, 3])
        with patch('phone_pair_tools.global_guidance.plan_route', return_value=plan):
            guide = GlobalGuidance(GRAPH)
            result = guide.update(0., [0., 0.], [1., 0.])
        self.assertEqual(result['guidance_kind'], 'bend')
        self.assertEqual(result['instruction'], 'turn_around')

    def test_verified_passage_transition_uses_the_next_leg_bearing(self):
        first = [[0., 0.], [-.8, 0.]]
        next_leg = [[-1.7, 0.], [-1.7, 12.]]
        plan = dict(route(first), guidance_segments_relative_xy=[first, next_leg],
                    guidance_path_relative_xy=first, first_passage_transition=True)
        with patch('phone_pair_tools.global_guidance.plan_route', return_value=plan):
            guide = GlobalGuidance(GRAPH)
            self.assertEqual(guide.update(0., [0., 0.], [0., 1.])['instruction'], 'straight')
            self.assertEqual(guide.update(.1, [-.4, 0.], [0., -1.])['instruction'], 'turn_around')
        self.assertEqual(guide.changed_plan, None)
        self.assertEqual(guide.plan['guidance_segments_relative_xy'], [first, next_leg])

    def test_announces_turn_before_end_of_reviewed_channel(self):
        approach = [[0., 0.], [0., 18.]]
        for side, sign in [('left', -1), ('right', 1)]:
            exit_leg = [[3.*sign, 18.], [3.*sign, 21.2], [7.*sign, 20.], [42.*sign, 17.]]
            plan = dict(route(approach), guidance_segments_relative_xy=[approach, exit_leg],
                        guidance_path_relative_xy=approach, first_transition_kind='reviewed_alias')
            with self.subTest(side=side), patch('phone_pair_tools.global_guidance.plan_route', return_value=plan):
                guide = GlobalGuidance(GRAPH)
                result = guide.update(0., [0., 0.], [0., 1.])
                self.assertEqual((result['guidance_kind'], result['instruction']), ('bend', side))
                self.assertEqual(guide.changed_plan['guidance_segments_relative_xy'], [approach, exit_leg])
                result = guide.update(.1, [0., .4], [0., -1.])
                self.assertEqual(result['instruction'], 'turn_around')

    def test_straight_reviewed_channel_join_does_not_announce_a_bend(self):
        approach = [[0., 0.], [0., 18.]]
        exit_leg = [[-3., 18.], [-3., 42.]]
        plan = dict(route(approach), guidance_segments_relative_xy=[approach, exit_leg],
                    guidance_path_relative_xy=approach, first_transition_kind='reviewed_alias')
        with patch('phone_pair_tools.global_guidance.plan_route', return_value=plan):
            result = GlobalGuidance(GRAPH).update(0., [0., 0.], [0., 1.])
        self.assertEqual(result['instruction'], 'straight')

    def test_confirmed_passage_alias_can_also_end_in_a_real_turn(self):
        approach = [[0., 0.], [0., 12.]]
        exit_leg = [[0., 13.], [16., 13.]]
        plan = dict(route(approach), guidance_path_relative_xy=approach,
                    guidance_segments_relative_xy=[approach, exit_leg], first_passage_transition=True)
        with patch('phone_pair_tools.global_guidance.plan_route', return_value=plan):
            result = GlobalGuidance(GRAPH).update(0., [0., 0.], [0., 1.])
        self.assertEqual((result['guidance_kind'], result['instruction']), ('bend', 'right'))

    def association_route(self):
        return dict(route(), start_projection=dict(node_id='__start', edge_id='a',
                    edge_fraction=.2, xy=[0., 0.], distance=.01))

    def test_consecutive_nearby_positions_supply_a_bounded_graph_hint(self):
        graph=dict(GRAPH,config=dict(max_snap_distance=.1))
        with patch('phone_pair_tools.global_guidance.plan_route', return_value=self.association_route()) as planner:
            guide=GlobalGuidance(graph)
            guide.update(0.,[0.,0.],[0.,1.])
            self.assertNotIn('previous_projection',planner.call_args.kwargs)
            guide.update(.1,[.02,0.],[1.,0.])
            self.assertEqual(planner.call_args.kwargs['previous_projection']['edge_id'],'a')
            self.assertAlmostEqual(planner.call_args.kwargs['max_network_distance'],.22)

    def test_heading_only_or_lost_position_clears_the_graph_hint(self):
        for heading_only in (False, True):
            with self.subTest(heading_only=heading_only), patch(
                    'phone_pair_tools.global_guidance.plan_route', return_value=self.association_route()) as planner:
                guide=GlobalGuidance(dict(GRAPH,config=dict(max_snap_distance=.1)))
                guide.update(0.,[0.,0.],[0.,1.])
                guide.update(.1,None,[1.,0.] if heading_only else None,heading_only=heading_only)
                guide.update(.2,[.02,0.],[0.,1.])
                self.assertNotIn('previous_projection',planner.call_args.kwargs)

    def test_time_gap_or_position_jump_cannot_reuse_the_graph_hint(self):
        for stamp,xy in ((.3,[.02,0.]),(.1,[.21,0.])):
            with self.subTest(stamp=stamp,xy=xy), patch(
                    'phone_pair_tools.global_guidance.plan_route', return_value=self.association_route()) as planner:
                guide=GlobalGuidance(dict(GRAPH,config=dict(max_snap_distance=.1)))
                guide.update(0.,[0.,0.],[0.,1.])
                guide.update(stamp,xy,[0.,1.])
                self.assertNotIn('previous_projection',planner.call_args.kwargs)

    def test_unresolved_ambiguity_clears_hint_and_suppresses_arrow(self):
        failed=dict(reachable=False,reason='ambiguous_start',path_relative_xy=[],chosen_edges=[])
        with patch('phone_pair_tools.global_guidance.plan_route',
                   side_effect=[self.association_route(),failed,self.association_route()]) as planner:
            guide=GlobalGuidance(dict(GRAPH,config=dict(max_snap_distance=.1)))
            guide.update(0.,[0.,0.],[0.,1.])
            result=guide.update(.1,[.02,0.],[0.,1.])
            self.assertEqual(result['state'],'ambiguous')
            self.assertIsNone(result['instruction'])
            guide.update(.2,[.03,0.],[0.,1.])
            self.assertNotIn('previous_projection',planner.call_args.kwargs)

    def test_invalid_geometry_never_generates_navigation(self):
        guide=GlobalGuidance(dict(GRAPH,navigation_enabled=False))
        result=guide.update(0,[0,0],[0,1])
        self.assertEqual(result['state'],'map_invalid')
        self.assertIsNone(result['instruction'])

    def test_repeated_unreachable_frames_do_not_republish_route_every_frame(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0]], [0, .2, .4], cell_width=.1)
        guide = GlobalGuidance(graph)
        self.assertEqual(guide.update(0., [10., 10.], [1., 0.])['state'], 'off_network')
        self.assertFalse(guide.changed_plan['reachable'])
        for time_s in (.033, .1, .2, .5, .99):
            self.assertEqual(guide.update(time_s, [10., 10.], [1., 0.])['state'], 'off_network')
            self.assertIsNone(guide.changed_plan)
        guide.update(1., [10., 10.], [1., 0.])
        self.assertEqual(guide.changed_plan['revision'], 2)

    def test_reachability_change_is_published_without_waiting_for_interval(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0]], [0, .2, .4], cell_width=.1)
        guide = GlobalGuidance(graph)
        guide.update(0., [10., 10.], [1., 0.])
        result = guide.update(.1, [0., 0.], [1., 0.])
        self.assertEqual(result['state'], 'guiding')
        self.assertTrue(guide.changed_plan['reachable'])
        result = guide.update(.2, [10., 10.], [1., 0.])
        self.assertEqual(result['state'], 'off_network')
        self.assertFalse(guide.changed_plan['reachable'])

    def test_changed_failure_reason_is_published_without_waiting_for_interval(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [0, .3], [1, .3], [2, .3]],
                                   [0, .2, .4, 9, 9.2, 9.4], cell_width=.1)
        guide = GlobalGuidance(graph)
        guide.update(0., [10., 10.], [1., 0.])
        self.assertEqual(guide.changed_plan['reason'], 'off_network_start')
        result = guide.update(.1, [1., .15], [1., 0.])
        self.assertEqual(result['state'], 'ambiguous')
        self.assertIsNotNone(guide.changed_plan)
        self.assertEqual(guide.changed_plan['reason'], 'ambiguous_start')

    def test_disconnected_branch_rejected_before_next_publish(self):
        graph=build_walked_graph([[0,0],[1,0],[2,0],[0,.3],[1,.3],[2,.3]],
                                [0,.2,.4,9,9.2,9.4],cell_width=.1)
        guide=GlobalGuidance(graph,goal_node_id='n2')
        self.assertEqual(guide.update(0,[0,0],[1,0])['state'],'guiding')
        result=guide.update(.2,[1,.3],[1,0])
        self.assertEqual(result['state'],'no_path')
        self.assertIsNone(result['instruction'])

    def test_fixed_route_arrival_cannot_bypass_global_distance(self):
        graph=build_walked_graph([[0,0],[1,0],[2,0]],[0,.2,.4],cell_width=.1)
        guide=GlobalGuidance(graph)
        for t,x in [(0,0),(.2,1),(.4,1.85),(.6,1.85),(.8,1.85)]:
            result=guide.update(t,[x,0],[1,0])
            self.assertNotEqual(result['state'],'arrived')

    def test_measured_nearby_position_off_road_reports_vicinity_without_arrival(self):
        graph=build_walked_graph([[0,0],[1,0],[2,0]],[0,.2,.4],cell_width=.1)
        graph['config']['max_snap_distance']=.03
        guide=GlobalGuidance(graph,goal_node_id='n2')
        self.assertEqual(guide.update(0,[2,.2],[1,0])['state'],'goal_vicinity')
        self.assertFalse(guide.plan['reachable'])
        self.assertIsNone(guide.update(.5,[2,.2],[1,0])['instruction'])
        self.assertEqual(guide.update(.6,None,[1,0],heading_only=True)['state'],'heading_only')
        self.assertEqual(guide.update(.7,[2,.31],[1,0])['state'],'off_network')

    def test_confirmed_goal_vicinity_ends_guidance_for_this_session(self):
        graph=build_walked_graph([[0,0],[1,0],[2,0]],[0,.2,.4],cell_width=.1)
        graph['config']['max_snap_distance']=.03
        guide=GlobalGuidance(graph,goal_node_id='n2')
        self.assertEqual(guide.update(0,[2,.29],[1,0])['state'],'goal_vicinity')
        self.assertEqual(guide.update(.2,[2,.29],[1,0])['state'],'goal_vicinity')
        self.assertEqual(guide.update(.4,[2,.29],[1,0])['state'],'arrived_vicinity')
        self.assertEqual(guide.update(.6,None,None)['state'],'arrived_vicinity')
        self.assertEqual(guide.update(.8,[1,0],[1,0])['state'],'arrived_vicinity')

    def test_lost_position_never_carries_old_arrow(self):
        with patch('phone_pair_tools.global_guidance.plan_route', return_value=route()):
            guide=GlobalGuidance(GRAPH)
            self.assertEqual(guide.update(0., [0.,0.], [0.,1.])['instruction'], 'straight')
            lost=guide.update(.1, None, [1.,0.], heading_only=True)
            self.assertEqual(lost['state'], 'heading_only')
            self.assertIsNone(lost['instruction'])
            self.assertEqual(lost['initial_delta_deg'], 90.)

    def test_remaining_route_preserves_guidance_state(self):
        with patch('phone_pair_tools.global_guidance.plan_route', side_effect=[route(), route([[0.,1.],[0.,100.]],['b'])]):
            guide=GlobalGuidance(GRAPH)
            guide.update(0., [0.,0.], [0.,1.])
            first=guide.guide
            guide.update(1., [0.,1.], [0.,1.])
            self.assertIs(first, guide.guide)
            self.assertEqual(guide.changed_plan['revision'], 2)

    def test_unreachable_route_clears_direction(self):
        failed=dict(reachable=False, reason='disconnected', path_relative_xy=[], chosen_edges=[])
        with patch('phone_pair_tools.global_guidance.plan_route', side_effect=[route(), failed]):
            guide=GlobalGuidance(GRAPH)
            guide.update(0., [0.,0.], [0.,1.])
            result=guide.update(1., [2.,1.], [0.,1.])
            self.assertEqual(result['state'], 'no_path')
            self.assertIsNone(result['instruction'])
            self.assertIsNone(guide.guide)

    def test_branch_replan_preserves_original_heading(self):
        branch=route([[2.,0.],[100.,0.]],['other'])
        with patch('phone_pair_tools.global_guidance.plan_route', side_effect=[route(),branch]):
            guide=GlobalGuidance(GRAPH)
            guide.update(0.,[0.,0.],[0.,1.])
            original=guide.guide
            result=guide.update(1.,[2.,0.],[1.,0.])
            self.assertIsNot(original,guide.guide)
            self.assertEqual(result['initial_delta_deg'],90.)
            self.assertEqual(result['instruction'],'straight')


if __name__=='__main__':
    unittest.main()
