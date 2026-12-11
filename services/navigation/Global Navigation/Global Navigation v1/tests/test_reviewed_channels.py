"""A user-confirmed road alias changes navigation, never measured geometry."""
import copy
import importlib
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from phone_pair_tools.global_graph import build_walked_graph, plan_route, prepare_route_graph
from phone_pair_tools.global_guidance import GlobalGuidance
from phone_pair_tools.confirmed_areas import ConfirmedArea


def raw_fixture():
    # One continuous outer road leads to the original goal. The inner visit has
    # no raw connector to it. A third aisle and the recorded upper gap stay apart.
    points = [[3, -2], [2, -1], [1, 0], [1, 2], [1, 4], [1, 6], [1, 8], [1, 10],
              [0, 10], [0, 8], [0, 6], [0, 4], [0, 2], [.5, 2], [.5, 8], [1, 10.5]]
    graph = build_walked_graph(points, [i*.2 for i in range(8)] + [10+i*.2 for i in range(5)] + [20, 20.6, 30],
                               source_ids=['outer']*8 + ['inner']*5 + ['third']*2 + ['after_gap'],
                               cell_width=.1, auto_junctions=False, max_step=10.)
    graph['default_goal_node_id'] = 'n0'
    graph['config']['max_snap_distance'] = .2
    return graph


class ReviewedChannelTests(unittest.TestCase):
    def reviewed(self):
        self.assertIsNotNone(importlib.util.find_spec('phone_pair_tools.reviewed_channels'),
                             'Explicit reviewed channel identity needs its own navigation layer')
        module = importlib.import_module('phone_pair_tools.reviewed_channels')
        graph = raw_fixture()
        graph['reviewed_channels'] = module.make_reviewed_channel_annotation(
            graph, channel_id='right_test', canonical_edge_ids=['e2', 'e3', 'e4', 'e5', 'e6'],
            alias_edge_groups=[dict(id='inner_visit', edge_ids=['e8', 'e9', 'e10'])],
            original_goal_node_id='n0', confirmation=dict(kind='user_explicit_same_passage', text='Use the outer road.'))
        return graph

    def test_floor_area_can_plan_from_between_recorded_trajectories(self):
        graph = self.reviewed()
        area = dict(id='entrance_floor', portals=['n0', 'n2'],
                    polygon_xy=[[.8, -2.4], [3.2, -2.4], [3.2, .2], [.8, .2]])
        graph['reviewed_channels']['confirmed_areas'] = [area]
        prepared = prepare_route_graph(graph)
        plan = plan_route(prepared, [2.8, -.2])
        self.assertFalse(plan['raw_reachable'])
        self.assertTrue(plan['reachable'])
        self.assertEqual(plan['navigation_projection']['floor_area_id'], 'entrance_floor')
        self.assertEqual(plan['navigation_path_segments_relative_xy'][0][0], [2.8, -.2])
        self.assertAlmostEqual(plan['cost'], math.hypot(.2, 1.8))
        self.assertEqual(plan_route(prepared, [3.3, -.2])['reason'], 'off_network_start')

    def test_confirmed_polygon_disallows_chord_across_an_outside_corner(self):
        area = ConfirmedArea([[0, 0], [4, 0], [4, 1], [1, 1], [1, 4], [0, 4]])
        self.assertTrue(area.covers_segment([.5, 4], [.5, .5]))
        self.assertFalse(area.covers_segment([.5, 4], [4, .5]))

    def test_confirmed_arrival_area_reports_as_soon_as_a_measured_pose_enters(self):
        graph = self.reviewed()
        graph['reviewed_channels']['arrival_area'] = [[2.6, -2.2], [3.25, -2.2], [3.25, -1.8], [2.6, -1.8]]
        guide = GlobalGuidance(graph)
        for t in (0., .2, .4, .6):
            self.assertNotEqual(guide.update(t, [3.26, -2.], [1., -1.])['state'], 'arrived_vicinity')
        self.assertEqual(guide.update(.7, [2.65, -2.1], [1., -1.])['state'], 'arrived_vicinity')
        self.assertEqual(guide.update(.8, None, None)['state'], 'arrived_vicinity')

    def test_alias_routes_on_outer_observation_without_moving_raw_start_or_goal(self):
        graph = self.reviewed(); before = copy.deepcopy(graph)
        result = plan_route(prepare_route_graph(graph), [0, 5], goal_node_id='n0')
        self.assertTrue(result['reachable'], result)
        self.assertEqual(result['start_projection']['xy'], [0., 5.])
        self.assertEqual(result['navigation_projection']['xy'], [1., 5.])
        self.assertEqual(result['goal_projection']['xy'], [3., -2.])
        self.assertAlmostEqual(result['cost'], 5+2*math.sqrt(2))
        self.assertEqual(result['navigation_path_segments_relative_xy'][0][0], [1., 5.])
        self.assertEqual(result['navigation_path_segments_relative_xy'][-1][-1], [3., -2.])
        self.assertEqual(graph, before)

    def test_both_observations_produce_the_same_canonical_guidance(self):
        graph = self.reviewed()
        first, second = GlobalGuidance(graph), GlobalGuidance(graph)
        a = first.update(0., [0, 5], [0, -1]); b = second.update(0., [1, 5], [0, -1])
        self.assertEqual(a['state'], 'guiding'); self.assertEqual(b['state'], 'guiding')
        self.assertEqual(a['target_yaw_deg'], b['target_yaw_deg'])
        self.assertEqual(first.controller_xy, second.controller_xy)
        self.assertTrue(first.uses_reviewed_channels)

    def test_original_snap_and_unrelated_aisle_remain_strict(self):
        graph = self.reviewed(); prepared = prepare_route_graph(graph)
        self.assertEqual(plan_route(prepared, [-.21, 5])['reason'], 'off_network_start')
        self.assertFalse(plan_route(prepared, [.5, 5])['reachable'])
        self.assertFalse(plan_route(prepared, [1, 10.5])['reachable'])

    def test_reviewed_passage_matches_between_recordings_within_reviewed_extent(self):
        graph = self.reviewed()
        graph['reviewed_channels']['passage_match_edges'] = ['e8', 'e9', 'e10']
        prepared = prepare_route_graph(graph)
        inside = plan_route(prepared, [.5, 5.])
        self.assertTrue(inside['reachable'])
        self.assertEqual(inside['navigation_projection']['xy'], [1., 5.])
        self.assertFalse(plan_route(prepared, [.5, 9.])['reachable'])
        self.assertFalse(plan_route(prepared, [-.3, 5.])['reachable'])

    def test_goal_area_routes_to_a_recorded_entrance_without_a_new_connector(self):
        graph = self.reviewed()
        graph['cell_width_new_map_units'] = .5
        module = importlib.import_module('phone_pair_tools.reviewed_channels')
        data = graph['reviewed_channels']
        data['geometry_sha256'] = module.geometry_fingerprint(graph)
        data['goal_area_nodes'] = ['n1']
        result = plan_route(prepare_route_graph(graph), [1., 5.])
        self.assertTrue(result['reachable'])
        self.assertEqual(result['goal_node_id'], 'n0')
        self.assertEqual(result['navigation_path_segments_relative_xy'][-1][-1], [2., -1.])
        self.assertAlmostEqual(result['cost'], 5+math.sqrt(2))
        self.assertEqual(GlobalGuidance(graph).update(0, [2., -1.], [1., -1.])['state'], 'near_goal')

    def test_approach_merges_only_the_overlapping_parts_of_two_visits(self):
        graph = self.reviewed()
        graph['cell_width_new_map_units'] = .3
        module = importlib.import_module('phone_pair_tools.reviewed_channels')
        data = graph['reviewed_channels']
        data['geometry_sha256'] = module.geometry_fingerprint(graph)
        data['approach_passages'] = [dict(axis=1, representative=['e2', 'e3', 'e4', 'e5'],
                                         other_visit=['e8', 'e9', 'e10'])]
        layer = prepare_route_graph(graph)
        result = plan_route(layer, [.5, 5.])
        self.assertEqual(result['start_projection']['association'], 'reviewed_passage')
        self.assertEqual(result['start_projection']['xy'], [1., 5.])
        self.assertFalse(plan_route(layer, [.5, 9.])['reachable'])
        self.assertFalse(plan_route(layer, [-.3, 5.])['reachable'])

    def test_merged_walkway_routes_parallel_visits_together_and_preserves_a_cross_branch(self):
        graph = self.reviewed()
        module = importlib.import_module('phone_pair_tools.reviewed_channels')
        visits = {'center': [[4.,-1.],[4.,2.],[4.,4.]],
                  'parallel': [[4.1,-1.],[4.1,1.],[4.1,4.]],
                  'branch': [[5.,1.]]}
        for name, points in visits.items():
            for i, xy in enumerate(points):
                graph['nodes'].append(dict(id=f'{name}{i}', xy=xy, source_id=name,
                                           walk_id=10+list(visits).index(name), height=None,
                                           time_s=15.+i, sample_index=20+i, landmark_ids=[]))
        coordinates = {n['id']:n['xy'] for n in graph['nodes']}
        for key,a,b in [('entrance','n0','center0'),('c0','center0','center1'),
                        ('c1','center1','center2'),('p0','parallel0','parallel1'),
                        ('p1','parallel1','parallel2'),('branch','parallel1','branch0')]:
            x,y = coordinates[a],coordinates[b]
            graph['edges'].append(dict(id=key,source=a,target=b,kind='observed',
                                       cost=math.dist(x,y),path_relative_xy=[x,y]))
        data = graph['reviewed_channels']
        data['geometry_sha256'] = module.geometry_fingerprint(graph)
        data['approach_passages'] = [dict(axis=1, representative=['c0','c1'],
                                         other_visit=['p0','p1'],merge_parallel=True)]
        prepared = prepare_route_graph(graph)
        self.assertEqual(prepared._reviewed.merged_visits.keys(), {'p0','p1'})
        walkway = prepared._graph['display_geometry']['channels']
        self.assertEqual(sum(c['id']=='passage:1:c0' for c in walkway),1)
        result = plan_route(prepared,[4.1,2.5])
        self.assertTrue(result['reachable'])
        self.assertAlmostEqual(result['navigation_path_segments_relative_xy'][0][0][0],4.)
        from_branch = plan_route(prepared,[4.8,1.])
        self.assertTrue(from_branch['reachable'])
        self.assertIn('branch',from_branch['navigation_route_tokens'])

    def test_goal_and_measured_arrival_remain_at_original_location(self):
        guidance = GlobalGuidance(self.reviewed())
        for t in (0., .2, .5):
            self.assertNotEqual(guidance.update(t, [1, 0], [0, -1])['state'], 'arrived')
        self.assertEqual(guidance.update(1., [3, -2], [1, -1])['state'], 'near_goal')
        self.assertEqual(guidance.update(1.4, [3, -2], [1, -1])['state'], 'arrived')
        self.assertEqual(guidance.goal, 'n0')

    def test_semantic_portal_is_rendered_as_separate_segments_without_a_chord(self):
        result = plan_route(prepare_route_graph(self.reviewed()), [0, 9])
        segments = result['navigation_path_segments_relative_xy']
        self.assertEqual(segments[0], [[0., 9.], [0., 8.]])
        self.assertEqual(segments[1][0], [1., 8.])
        self.assertTrue(all(len(p) >= 2 for p in segments))
        self.assertFalse(any(a == [0., 8.] and b == [1., 8.]
                             for p in segments for a, b in zip(p, p[1:])))

    def test_portal_end_is_not_presented_as_final_arrival_and_loss_clears_control_xy(self):
        guidance = GlobalGuidance(self.reviewed())
        guidance.update(0., [0, 9], [0, -1])
        for t, y in ((.1, 8.5), (.2, 8.1), (.3, 8.01), (.4, 8.)):
            result = guidance.update(t, [0, y], [0, -1])
            self.assertEqual(result['state'], 'guiding', (y, result))
            self.assertIsNotNone(result['instruction'])
        self.assertEqual(guidance.update(.5, None, None)['state'], 'lost')
        self.assertIsNone(guidance.controller_xy)

    def test_binding_rejects_geometry_edits_and_goal_aliases(self):
        graph = self.reviewed(); graph['nodes'][0]['xy'][0] += .01
        with self.assertRaises(ValueError):
            prepare_route_graph(graph)
        graph = self.reviewed(); graph['reviewed_channels']['original_goal_node_id'] = 'n7'
        with self.assertRaises(ValueError):
            prepare_route_graph(graph)

    def test_prepared_reviewed_snapshot_owns_raw_costs_after_caller_edit(self):
        graph = self.reviewed(); prepared = prepare_route_graph(graph)
        before = plan_route(prepared, [2.5, -1.5])
        graph['edges'][0]['cost'] += 100.
        graph['edges'][0]['path_relative_xy'][0][0] += 50.
        graph['nodes'][0]['xy'][0] += 50.
        self.assertEqual(plan_route(prepared, [2.5, -1.5]), before)

    def test_portal_side_look_keeps_reorientation_instead_of_straight(self):
        guidance = GlobalGuidance(self.reviewed())
        guidance.update(0., [0, 9], [0, -1])
        for t, y in ((.1, 8.5), (.2, 8.1), (.3, 8.01), (.4, 8.)):
            result = guidance.update(t, [0, y], [1, 0])
            self.assertEqual(result['instruction'], 'right', (y, result))
            self.assertEqual(result['guidance_kind'], 'reorient')

    def test_unannotated_map_keeps_raw_disconnection_and_controller_coordinates(self):
        graph = raw_fixture()
        result = plan_route(prepare_route_graph(graph), [0, 5])
        self.assertEqual(result['reason'], 'disconnected')
        self.assertNotIn('navigation_projection', result)
        guidance = GlobalGuidance(graph)
        self.assertFalse(getattr(guidance, 'uses_reviewed_channels', False))

    def test_alternative_goal_keeps_original_raw_guidance_and_control_coordinate(self):
        guidance = GlobalGuidance(self.reviewed(), goal_node_id='n8')
        result = guidance.update(0., [0., 5.], [0., 1.])
        self.assertEqual(result['state'], 'guiding')
        self.assertEqual(guidance.controller_xy, [0., 5.])
        self.assertEqual(guidance.plan['goal_node_id'], 'n8')
        self.assertNotIn('navigation_projection', guidance.plan)


if __name__ == '__main__':
    unittest.main()
