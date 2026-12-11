"""Evidence-supported channel identity must not change observed topology."""
import copy
import importlib
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from phone_pair_tools.global_graph import build_walked_graph, plan_route, prepare_route_graph
from phone_pair_tools.global_guidance import GlobalGuidance
from phone_pair_tools.route_guidance import RouteGuidance


def parallel_graph(*, supported=True, gap=False, reverse=False):
    first = [[0, 0], [1, 0], [2, 0], [3, 0]]
    second = [[0, .1], [1, .1], [2, .1], [3, .1]]
    if reverse:
        second.reverse()
    landmarks = [[1, 2, 3]] * 4 + ([[1, 2, 3]] * 4 if supported else [[4, 5, 6]] * 4)
    graph = build_walked_graph(first + second, [0, .2, .4, .6, 10, 10.2, 10.4, 10.6],
                              source_ids=['a'] * 4 + ['b'] * 4, landmark_ids=landmarks,
                              valid=[True] * 5 + [not gap] + [True] * 2,
                              heights=[0] * 8, cell_width=.1, auto_junctions=False)
    graph['config']['max_snap_distance'] = .2
    return graph


def joined_parallel_graph(third=False, fork=False):
    points = [[0, 0], [1, 0], [2, 0], [3, 0], [0, .1], [1, .1], [2, .1], [3, 0]]
    stamps = [0, .2, .4, .6, 10, 10.2, 10.4, 10.6]
    sources = ['a'] * 4 + ['b'] * 4
    landmarks = [[1, 2, 3]] * 8
    if fork:
        points = points[:-1] + [[2, 1], [3, 1], [3, 0]]
        stamps = stamps[:-1] + [10.6, 10.8, 11.]
        sources = sources[:-1] + ['b'] * 3
        landmarks = [[1, 2, 3]] * len(points)
    if third:
        points += [[x, .1] for x in range(4)]
        stamps += [20, 20.2, 20.4, 20.6]
        sources += ['c'] * 4
        landmarks += [[4, 5, 6]] * 4
    graph = build_walked_graph(points, stamps, source_ids=sources, landmark_ids=landmarks, cell_width=.1)
    graph['config']['max_snap_distance'] = .2
    return graph


class ChannelGeometryTests(unittest.TestCase):
    def metadata(self, graph):
        spec = importlib.util.find_spec('phone_pair_tools.channel_geometry')
        self.assertIsNotNone(spec, 'channel geometry must derive evidence-backed intervals')
        return importlib.import_module('phone_pair_tools.channel_geometry').derive_channel_geometry(graph)

    def test_duplicate_intervals_need_repeated_landmark_support(self):
        graph = parallel_graph()
        before = copy.deepcopy(graph)
        data = self.metadata(graph)
        pairs = {frozenset(pair) for pair in data['equivalent_edge_pairs']}
        self.assertIn(frozenset(('e0', 'e3')), pairs)
        self.assertIn(frozenset(('e1', 'e4')), pairs)
        self.assertEqual(graph, before)
        self.assertTrue(all(len(c['path_relative_xy']) == 2 for c in data['channels']))
        self.assertLess(sum(len(c['edge_ids']) for c in data['channels']), 6)

    def test_distance_without_landmarks_never_merges_parallel_aisles(self):
        self.assertEqual(self.metadata(parallel_graph(supported=False))['equivalent_edge_pairs'], [])

    def test_grouping_evidence_radius_does_not_expand_navigation_snap(self):
        graph = parallel_graph()
        graph['config']['max_snap_distance'] = .04
        data = self.metadata(graph)
        self.assertIn(['e0', 'e3'], data['equivalent_edge_pairs'])
        self.assertEqual(plan_route(prepare_route_graph(graph), [.5, .05], goal_node_id='n3')['reason'],
                         'off_network_start')

    def test_direct_pairs_cannot_transitively_collapse_a_third_parallel_track(self):
        graph = build_walked_graph([[x, y] for y in (0, .08, .16) for x in (0, 1, 2, 3)],
                                  [s+dt for s in (0, 10, 20) for dt in (0, .2, .4, .6)],
                                  source_ids=[s for s in 'abc' for _ in range(4)],
                                  landmark_ids=[[1, 2, 3]] * 12, cell_width=.1,
                                  auto_junctions=False)
        graph['config']['max_snap_distance'] = .04
        data = self.metadata(graph)
        pairs = {frozenset(pair) for pair in data['equivalent_edge_pairs']}
        self.assertIn(frozenset(('e0', 'e3')), pairs)
        self.assertIn(frozenset(('e3', 'e6')), pairs)
        self.assertNotIn(frozenset(('e0', 'e6')), pairs)
        self.assertNotIn('e6', data['hidden_edge_representatives'])

    def test_missing_pose_cannot_supply_contiguous_duplicate_support(self):
        self.assertEqual(self.metadata(parallel_graph(gap=True))['equivalent_edge_pairs'], [])

    def test_opposite_recording_direction_can_support_same_passage(self):
        pairs = {frozenset(pair) for pair in self.metadata(parallel_graph(reverse=True))['equivalent_edge_pairs']}
        self.assertIn(frozenset(('e0', 'e5')), pairs)

    def test_shared_landmarks_do_not_fold_u_turn_or_crossing_into_parallel_channel(self):
        for points in ([[0, 0], [1, 0], [2, 0], [2, .1], [1, .1], [0, .1]],
                       [[0, 0], [1, 0], [2, 0], [1, -1], [1, 0], [1, 1]]):
            graph = build_walked_graph(points, [i*.2 for i in range(6)],
                                       landmark_ids=[[1, 2, 3]] * 6, cell_width=.1, auto_junctions=False)
            self.assertEqual(self.metadata(graph)['equivalent_edge_pairs'], [])

    def test_same_track_stays_associated_when_supported_duplicate_becomes_closer(self):
        graph = parallel_graph()
        prepared = prepare_route_graph(graph)
        prior = plan_route(prepared, [.4, 0], goal_node_id='n3')['start_projection']
        result = plan_route(prepared, [.5, .09], goal_node_id='n3',
                            previous_projection=prior, max_network_distance=.3)
        self.assertTrue(result['reachable'], result)
        self.assertEqual(result['start_projection']['edge_id'], 'e0')
        self.assertAlmostEqual(result['start_projection']['distance'], .09)
        self.assertEqual(result['start_projection']['association'], 'supported_channel_continuity')
        self.assertEqual(result['start_projection']['nearest_edge_id'], 'e3')
        self.assertAlmostEqual(result['cost'], 2.5)
        self.assertEqual(result['path_relative_xy'][0], [.5, 0.])

    def test_initial_duplicate_tie_resolves_only_with_compatible_existing_route(self):
        graph = joined_parallel_graph()
        result = plan_route(prepare_route_graph(graph), [.5, .05], goal_node_id='n3')
        self.assertTrue(result['reachable'], result)
        self.assertEqual(result['start_projection']['association'], 'supported_channel_initial')
        self.assertEqual(result['start_projection']['edge_id'], 'e0')
        self.assertEqual(result['cost'], 2.5)

    def test_initial_duplicate_tie_with_unrelated_third_contender_remains_ambiguous(self):
        result = plan_route(prepare_route_graph(joined_parallel_graph(third=True)), [.5, .05], goal_node_id='n3')
        self.assertEqual(result['reason'], 'ambiguous_start')

    def test_initial_duplicate_tie_cannot_choose_different_fork_routes(self):
        result = plan_route(prepare_route_graph(joined_parallel_graph(fork=True)), [.5, .05], goal_node_id='n3')
        self.assertEqual(result['reason'], 'ambiguous_start')

    def test_initial_duplicate_tie_cannot_connect_a_disconnected_goal(self):
        result = plan_route(prepare_route_graph(parallel_graph()), [.5, .05], goal_node_id='n3')
        self.assertEqual(result['reason'], 'ambiguous_start')

    def test_initial_route_compatibility_is_recomputed_for_changed_goal(self):
        prepared = prepare_route_graph(joined_parallel_graph())
        self.assertTrue(plan_route(prepared, [.5, .05], goal_node_id='n3')['reachable'])
        self.assertEqual(plan_route(prepared, [.5, .05], goal_node_id='n6')['reason'], 'ambiguous_start')
        self.assertTrue(plan_route(prepared, [.5, .05], goal_node_id='n3')['reachable'])

    def test_initial_fallback_cannot_override_an_exhausted_motion_hint(self):
        prepared = prepare_route_graph(joined_parallel_graph())
        prior = plan_route(prepared, [.4, 0], goal_node_id='n3')['start_projection']
        result = plan_route(prepared, [1.5, .05], goal_node_id='n3',
                            previous_projection=prior, max_network_distance=.3)
        self.assertEqual(result['reason'], 'ambiguous_start')

    def test_malformed_edge_hint_never_bypasses_ambiguous_projection(self):
        prepared = prepare_route_graph(parallel_graph(supported=False))
        result = plan_route(prepared, [.5, .05], goal_node_id='n3',
                            previous_projection={'edge_id': [], 'xy': [.4, 0]}, max_network_distance=.3)
        self.assertEqual(result['reason'], 'ambiguous_start')

    def test_channel_identity_never_connects_duplicate_disconnected_walks(self):
        graph = parallel_graph()
        result = plan_route(prepare_route_graph(graph), [.5, 0], goal_node_id='n7')
        self.assertEqual(result['reason'], 'disconnected')

    def test_nearest_prior_track_does_not_switch_to_accessible_duplicate_at_junction(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [3, 0],
                                    [0, 0], [1, .1], [2, .1], [3, .1]],
                                   [0, .2, .4, .6, 10, 10.2, 10.4, 10.6],
                                   source_ids=['a'] * 4 + ['b'] * 4,
                                   landmark_ids=[[1, 2, 3]] * 8, cell_width=.1)
        graph['config']['max_snap_distance'] = .2
        prepared = prepare_route_graph(graph)
        prior = plan_route(prepared, [.1, 0], goal_node_id='n3')['start_projection']
        result = plan_route(prepared, [.15, 0], goal_node_id='n3',
                            previous_projection=prior, max_network_distance=.4)
        self.assertEqual(result['start_projection']['edge_id'], 'e0')
        self.assertEqual(result['start_projection']['distance'], 0.)

    def test_unsupported_nearest_parallel_track_still_changes_topology(self):
        graph = parallel_graph(supported=False)
        prepared = prepare_route_graph(graph)
        prior = plan_route(prepared, [.4, 0], goal_node_id='n3')['start_projection']
        result = plan_route(prepared, [.5, .09], goal_node_id='n3',
                            previous_projection=prior, max_network_distance=.3)
        self.assertEqual(result['reason'], 'disconnected')

    def test_continuity_cannot_expand_snap_or_motion_budget(self):
        graph = parallel_graph(); graph['config']['max_snap_distance'] = .12
        prepared = prepare_route_graph(graph)
        prior = plan_route(prepared, [.4, 0], goal_node_id='n3')['start_projection']
        for xy, budget in (([.5, .15], .3), ([1.5, .09], .3)):
            result = plan_route(prepared, xy, goal_node_id='n3', previous_projection=prior,
                                max_network_distance=budget)
            self.assertFalse(result['reachable'])

    def test_display_retains_junction_and_raw_arc_length(self):
        graph = build_walked_graph([[0, 0], [1, .03], [2, 0], [3, 0], [2, -1], [2, 1]],
                                  [0, .2, .4, .6, 10, 10.2], landmark_ids=[[1, 2, 3]] * 6,
                                  cell_width=.1)
        result = plan_route(prepare_route_graph(graph), [0, 0], goal_node_id='n3')
        self.assertIn('display_path_relative_xy', result)
        # Mathematical junctions stay in topology/network display metadata;
        # the active cue course does not invent a turn on this straight road.
        self.assertIn([2., 0.], result['path_relative_xy'])
        self.assertIn('n2', self.metadata(graph)['anchor_node_ids'])
        self.assertGreater(result['cost'], 3.)
        self.assertEqual(result['path_relative_xy'][1], [1., .03])
        self.assertNotIn([1., .03], result['display_path_relative_xy'])

    def test_global_loss_clears_channel_association_and_never_holds_arrow(self):
        guidance = GlobalGuidance(parallel_graph(), goal_node_id='n3')
        self.assertEqual(guidance.update(0, [.4, 0], [1, 0])['state'], 'guiding')
        self.assertEqual(guidance.update(.1, [.5, .09], [1, 0])['state'], 'guiding')
        original = guidance.guide
        self.assertEqual(guidance.update(.2, [.6, .01], [1, 0])['state'], 'guiding')
        self.assertIs(guidance.guide, original)
        self.assertIsNone(guidance.update(.3, None, [1, 0], heading_only=True)['instruction'])
        self.assertIsNone(guidance.previous_projection)
        self.assertIsNone(guidance.guide)
        result = guidance.update(.4, [.7, .09], [1, 0])
        self.assertEqual(result['state'], 'no_path')
        self.assertIsNone(result['instruction'])

    def test_destination_reversal_on_same_raw_edge_resets_bearing_course(self):
        graph = build_walked_graph([[0, 0], [10, 0]], [0, .2], cell_width=.1)
        graph['config']['max_snap_distance'] = .2
        guidance = GlobalGuidance(graph, goal_node_id='n1')
        initial = guidance.update(0., [5., 0], [1, 0])
        original = guidance.guide
        self.assertEqual(initial['target_yaw_deg'], 90.)
        guidance.goal = 'n0'
        changed = guidance.update(.1, [4.99, 0], [1, 0])
        self.assertIsNot(guidance.guide, original)
        self.assertEqual(changed['target_yaw_deg'], -90.)
        self.assertEqual(changed['instruction'], 'turn_around')

    def test_actual_junction_branch_change_resets_course(self):
        graph = build_walked_graph([[-2, 0], [0, 0], [2, 0], [0, -2], [0, 2]],
                                  [0, .2, .4, 10, 10.2], landmark_ids=[[1, 2, 3]] * 5,
                                  cell_width=.1)
        guidance = GlobalGuidance(graph, goal_node_id='n2')
        guidance.update(0., [0, -.1], [0, 1])
        original = guidance.guide
        guidance.update(.1, [-.1, 0], [1, 0])
        self.assertIsNot(guidance.guide, original)
        self.assertEqual(guidance.plan['display_path_relative_xy'][-1], [2., 0.])

    def test_jitter_across_keyframe_preserves_directed_channel_controller(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [3, 0]],
                                  [0, .2, .4, .6], cell_width=.1)
        guidance = GlobalGuidance(graph)
        guidance.update(0., [1.01, 0], [1, 0])
        original = guidance.guide
        guidance.update(.1, [.99, 0], [1, 0])
        self.assertIs(guidance.guide, original)

    def test_arrival_still_requires_measured_goal_and_dwell_after_loss(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0]], [0, .2, .4], cell_width=.1)
        guidance = GlobalGuidance(graph)
        self.assertEqual(guidance.update(0., [1.99, 0], [1, 0])['state'], 'near_goal')
        self.assertEqual(guidance.update(.3, None, None)['state'], 'lost')
        self.assertEqual(guidance.update(.4, [1.99, 0], [1, 0])['state'], 'near_goal')
        self.assertEqual(guidance.update(.7, [1.99, 0], [1, 0])['state'], 'near_goal')
        self.assertEqual(guidance.update(.8, [1.99, 0], [1, 0])['state'], 'arrived')

    def test_noisy_near_straight_channel_has_no_artificial_turn_instruction(self):
        graph = build_walked_graph([[i*.1, .01 if i % 2 else -.01] for i in range(31)],
                                  [i*.2 for i in range(31)], cell_width=.1)
        guidance = GlobalGuidance(graph)
        for i in range(20):
            result = guidance.update(i*.1, [i*.1, 0], [1, 0])
            self.assertEqual(result['instruction'], 'straight')

    def test_sustained_rounded_right_bend_is_one_maneuver(self):
        points = [[0, -5], [0, -2]] + [[2-2*math.cos(t), 2*math.sin(t)]
                  for t in np.linspace(0, math.pi/2, 7)] + [[5, 2], [8, 2]]
        graph = build_walked_graph(points, [i*.2 for i in range(len(points))],
                                  cell_width=.1, auto_junctions=False)
        graph['config']['max_snap_distance'] = .02
        plan = plan_route(prepare_route_graph(graph), points[0])
        guide = RouteGuidance(dict(cell_width_new_map_units=.1, path_relative_xy=plan['path_relative_xy'],
                                   course_path_indices=plan['display_path_indices']))
        self.assertEqual(len(guide.turn_angles), 1)
        self.assertGreater(guide.turn_angles[0], 75.)

    def test_training_initial_course_keeps_major_turns_without_subcell_maneuver_legs(self):
        fixture = json.loads((Path(__file__).parent/'fixtures/training_initial_course_20261204.json').read_text())
        count = len(fixture['path_relative_xy'])
        times = np.r_[0., np.cumsum(np.linalg.norm(np.diff(fixture['path_relative_xy'], axis=0), axis=1))].tolist()
        graph = build_walked_graph(fixture['path_relative_xy'], times,
                                  cell_width=fixture['cell_width_new_map_units'], auto_junctions=False,
                                  max_step=100., max_time_gap_s=100.)
        graph['config']['max_snap_distance'] = .024316083703863015
        plan = plan_route(prepare_route_graph(graph), current_time_s=0.)
        guide = RouteGuidance(dict(fixture, course_path_indices=plan['display_path_indices']))
        self.assertTrue(any(70 < angle < 90 for angle in guide.turn_angles))
        self.assertLessEqual(len(guide.turn_angles), 3)
        self.assertTrue(all(span >= 1. for span in np.diff(guide.course_arc)))

    def test_explicit_course_preserves_small_real_bend_and_raw_arc(self):
        route = dict(cell_width_new_map_units=1., path_relative_xy=[[0, 0], [10, 0], [10, 1], [20, 1]])
        default = RouteGuidance(route)
        explicit = RouteGuidance(dict(route, course_path_indices=[0, 1, 2, 3]))
        self.assertEqual(len(default.course_yaw), 1)
        self.assertEqual(len(explicit.course_yaw), 3)
        np.testing.assert_array_equal(default.arc, explicit.arc)
        self.assertEqual(float(explicit.arc[-1]), 21.)

    def test_explicit_course_requires_ordered_original_vertices_and_both_ends(self):
        route = dict(cell_width_new_map_units=1., path_relative_xy=[[0, 0], [10, 0], [10, 10]])
        for indices in ([1, 2], [0, 1], [0, 2, 1], [0, 1, 1, 2], [0, 3], [0, 1.5, 2]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                RouteGuidance(dict(route, course_path_indices=indices))


if __name__ == '__main__':
    unittest.main()
