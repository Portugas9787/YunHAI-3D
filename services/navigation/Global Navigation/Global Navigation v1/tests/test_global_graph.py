"""Safety contracts for routing on recorded walking evidence only."""
import json
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from phone_pair_tools.global_graph import build_walked_graph, plan_route


class WalkedGraphTests(unittest.TestCase):
    def test_gap_does_not_create_unobserved_connection(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [3, 0]], [0, .5, 3, 3.5])
        plan = plan_route(graph, current_time_s=0)
        self.assertFalse(plan["reachable"])
        self.assertEqual(plan["reason"], "disconnected")
        self.assertEqual(len(graph["edges"]), 2)

    def test_position_jump_is_not_an_observed_walk(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [100, 0], [101, 0]],
                                   [0, .5, 1, 1.5, 2])
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertTrue(any(item["reason"] == "implausible_step" for item in graph["breaks"]))

    def test_adaptive_sampling_preserves_a_continuous_walk(self):
        # The same plausible walk speeds up from .2 to .45 map units/s.
        # Adaptive keyframes then change from .2 s to .65 s apart.
        times = [0, .2, .4, .6, .8, 1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.4, 2.6, 2.8, 3,
                 3.65, 4.3, 4.95, 5.6]
        positions = [0, .04, .08, .12, .16, .20, .24, .28, .32, .36, .40, .44, .48, .52, .56, .60,
                     .8925, 1.185, 1.4775, 1.77]
        graph = build_walked_graph([[x, 0] for x in positions], times)
        plan = plan_route(graph, current_time_s=0)
        self.assertTrue(plan["reachable"], plan)
        self.assertAlmostEqual(plan["cost"], 1.77)
        self.assertEqual(graph["breaks"], [])

    def test_speed_jump_still_breaks_with_the_larger_default_step_cap(self):
        graph = build_walked_graph([[0, 0], [.04, 0], [.08, 0], [.12, 0], [.16, 0],
                                    [.20, 0], [.24, 0], [.28, 0], [.32, 0], [.36, 0], [.76, 0]],
                                   [0, .2, .4, .6, .8, 1, 1.2, 1.4, 1.6, 1.8, 2])
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertTrue(any(item["reason"] == "implausible_step" for item in graph["breaks"]))

    def test_explicit_max_step_remains_a_hard_cap(self):
        graph = build_walked_graph([[0, 0], [.1, 0], [.2, 0], [.5, 0]],
                                   [0, .2, .4, 1.05], max_step=.2)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertEqual(graph["config"]["max_step"], .2)

    def test_recording_cadence_allows_normal_one_hz_observations(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [3, 0]], [0, 1, 2, 3],
                                   source_ids=["one_hz"] * 4)
        plan = plan_route(graph, current_time_s=0)
        self.assertTrue(plan["reachable"], plan)
        self.assertEqual(plan["cost"], 3)

    def test_missing_pose_breaks_even_inside_the_recording_time_limit(self):
        graph = build_walked_graph([[0, 0], [1, 0], [1.2, 0], [2, 0], [3, 0]],
                                   [0, 1, 1.2, 2, 3], valid=[True, True, False, True, True],
                                   source_ids=["one_hz"] * 5)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertTrue(any(b["reason"] == "invalid_pose_gap" for b in graph["breaks"]))

    def test_recording_change_never_creates_a_temporal_edge(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0]],
                                   [0, 1, 2, 2.2, 3.2, 4.2],
                                   source_ids=["first"] * 3 + ["second"] * 3)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertEqual(len([e for e in graph["edges"] if e["kind"] == "observed"]), 4)
        self.assertTrue(any(b["reason"] == "recording_boundary" for b in graph["breaks"]))

    def test_long_gap_does_not_inflate_a_recordings_normal_cadence(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [3, 0]], [0, 1, 11, 12],
                                   source_ids=["one_hz"] * 4)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertTrue(any(b["reason"] == "time_gap" for b in graph["breaks"]))

    def test_close_parallel_passages_remain_disconnected(self):
        xy = [[0, 0], [1, 0], [2, 0], [0, .1], [1, .1], [2, .1]]
        graph = build_walked_graph(xy, [0, .5, 1, 10, 10.5, 11], junction_radius=1.1)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertFalse(any(e["kind"] == "junction" for e in graph["edges"]))
        ambiguous = plan_route(graph, [1, .05], max_snap_distance=.2)
        self.assertFalse(ambiguous["reachable"])
        self.assertEqual(ambiguous["reason"], "ambiguous_start")

    def crossing(self, **kwargs):
        xy = [[-2, 0], [-1, 0], [0, 0], [1, 0], [2, 0],
              [0, -2], [0, -1], [0, 0], [0, 1], [0, 2]]
        return build_walked_graph(xy, [0, .5, 1, 1.5, 2, 10, 10.5, 11, 11.5, 12],
                                  junction_radius=2.1, **kwargs)

    def test_observed_crossing_with_shared_landmarks_routes_over_actual_legs(self):
        graph = self.crossing(landmark_ids=[[1, 2, 3, 4]] * 10)
        plan = plan_route(json.loads(json.dumps(graph)), current_time_s=0)
        self.assertTrue(plan["reachable"], plan)
        self.assertAlmostEqual(plan["cost"], 4)
        self.assertEqual(plan["path_relative_xy"], [[-2., 0.], [-1., 0.], [0., 0.], [0., 1.], [0., 2.]])
        self.assertTrue(any(c["accepted"] for c in graph["junction_candidates"]))
        self.assertTrue(any(e["kind"] == "junction" for e in graph["edges"]))

    def test_junction_splits_observed_segments_at_their_interior_crossing(self):
        xy = [[-2, 0], [-1, 0], [1, 0], [2, 0], [0, -2], [0, -1], [0, 1], [0, 2]]
        graph = build_walked_graph(xy, [0, .5, 1, 1.5, 10, 10.5, 11, 11.5],
                                   junction_radius=2.1, landmark_ids=[[1, 2, 3]] * 8)
        plan = plan_route(graph, current_time_s=0)
        self.assertTrue(plan["reachable"], plan)
        self.assertAlmostEqual(plan["cost"], 4)
        self.assertIn([0., 0.], plan["path_relative_xy"])
        self.assertTrue(any(n["sample_index"] is None for n in graph["nodes"]))
        self.assertTrue(plan_route(graph, [0, 0])["reachable"])

    def test_sparse_crossing_keeps_the_actual_edge_endpoint_evidence(self):
        graph = build_walked_graph([[-1, 0], [1, 0], [0, -1], [0, 1]], [0, 1, 10, 11],
                                   source_ids=["horizontal", "horizontal", "vertical", "vertical"],
                                   junction_radius=.1, heights=[0] * 4,
                                   landmark_ids=[[1, 2, 3, 4, 5]] * 4)
        plan = plan_route(graph, current_time_s=0)
        self.assertTrue(plan["reachable"], plan)
        self.assertEqual(plan["path_relative_xy"], [[-1., 0.], [0., 0.], [0., 1.]])
        self.assertAlmostEqual(plan["cost"], 2)
        self.assertTrue(any(c["accepted"] for c in graph["junction_candidates"]))

    def test_tiny_jitter_crossing_does_not_become_a_walked_junction(self):
        xy = [[10, 0], [11, 0], [12, 0], [13, 0], [14, 0], [15, 0],
              [-.001, 0], [.001, 0], [0, -.001], [0, .001]]
        graph = build_walked_graph(xy, [0, .5, 1, 1.5, 2, 2.5, 10, 10.5, 20, 20.5],
                                   heights=[0] * 10, landmark_ids=[[1, 2, 3, 4, 5]] * 10)
        self.assertFalse(plan_route(graph, current_time_s=10)["reachable"])
        self.assertTrue(graph["junction_candidates"])
        self.assertTrue(all(not c["accepted"] for c in graph["junction_candidates"]))

    def test_unregistered_gap_cannot_supply_a_crossing_edge(self):
        graph = build_walked_graph([[-1, 0], [0, 0], [1, 0], [0, -1], [0, 1]],
                                   [0, .5, 1, 10, 10.5], valid=[True, False, True, True, True],
                                   landmark_ids=[[1, 2, 3, 4, 5]] * 5)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertFalse(any(e["kind"] == "junction" for e in graph["edges"]))

    def test_parallel_branches_are_ambiguous_even_if_connected_elsewhere(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [2, .1], [1, .1], [0, .1]],
                                   [0, .5, 1, 1.5, 2, 2.5])
        self.assertEqual(graph["component_count"], 1)
        for snap_distance in (.2, 2.):
            with self.subTest(snap_distance=snap_distance):
                plan = plan_route(graph, [1, .05], max_snap_distance=snap_distance)
                self.assertFalse(plan["reachable"])
                self.assertEqual(plan["reason"], "ambiguous_start")

    def nearby_observed_junction(self, **kwargs):
        # The short segment from (.1, 0) to the crossing at (.12, 0)
        # is not among the closest projections, but it is an observed connector.
        xy = [[-.2, 0], [-.1, 0], [0, 0], [.1, 0], [.2, 0], [.3, 0],
              [-.2, .08], [-.1, .055], [0, .03], [.12, 0], [.24, -.03]]
        return build_walked_graph(xy, [0, .5, 1, 1.5, 2, 2.5, 10, 10.5, 11, 11.5, 12],
                                  landmark_ids=[[1, 2, 3]] * len(xy), **kwargs)

    def test_nearby_junction_includes_observed_noncontending_connectors(self):
        graph = self.nearby_observed_junction()
        plan = plan_route(graph, [.08, .005])
        self.assertTrue(plan["reachable"], plan)
        self.assertEqual(plan["reason"], "ok")
        self.assertLess(plan["start_projection"]["distance"], .006)
        self.assertEqual(plan["path_relative_xy"][-1], [.24, -.03])

    def test_nearby_unjoined_passages_remain_ambiguous(self):
        graph = self.nearby_observed_junction(auto_junctions=False)
        plan = plan_route(graph, [.08, .005])
        self.assertFalse(plan["reachable"])
        self.assertEqual(plan["reason"], "ambiguous_start")

    def test_projection_outside_snap_cannot_create_ambiguity(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [0, .103], [1, .103], [2, .103]],
                                   [0, .5, 1, 10, 10.5, 11])
        plan = plan_route(graph, [1, .05], goal_node_id="n2", max_snap_distance=.05)
        self.assertTrue(plan["reachable"], plan)
        self.assertEqual(plan["start_projection"]["xy"], [1., 0.])

    def test_previous_interior_projection_resolves_only_the_accessible_passage(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [0, .1], [1, .1], [2, .1]],
                                   [0, .5, 1, 10, 10.5, 11])
        previous = plan_route(graph, [.4, 0], goal_node_id="n2")["start_projection"]
        self.assertEqual(plan_route(graph, [.5, .05], goal_node_id="n2")["reason"], "ambiguous_start")
        # Both endpoints are farther than this budget; direct same-edge travel
        # from the previous interior projection is still supported by the edge.
        plan = plan_route(graph, [.5, .05], goal_node_id="n2", previous_projection=previous,
                          max_network_distance=.15)
        self.assertTrue(plan["reachable"], plan)
        self.assertEqual(plan["start_projection"]["xy"], [.5, 0.])
        self.assertEqual(plan["start_projection"]["association"], "bounded_previous_projection")
        self.assertAlmostEqual(plan["start_projection"]["network_distance_from_previous"], .1)

    def test_previous_projection_does_not_choose_between_two_accessible_passages(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [2, .1], [1, .1], [0, .1]],
                                   [0, .5, 1, 1.5, 2, 2.5])
        previous = plan_route(graph, [.9, 0])["start_projection"]
        plan = plan_route(graph, [1, .05], previous_projection=previous, max_network_distance=3)
        self.assertFalse(plan["reachable"])
        self.assertEqual(plan["reason"], "ambiguous_start")

    def test_previous_projection_can_select_an_accessible_local_junction(self):
        graph = build_walked_graph([[-1, -.01], [1, -.01], [-1, 0], [1, 0], [0, -1], [0, 1]],
                                   [0, .5, 10, 10.5, 20, 20.5],
                                   landmark_ids=[[7, 8, 9]] * 2 + [[1, 2, 3]] * 4)
        previous = plan_route(graph, [-.05, 0], max_snap_distance=.1)["start_projection"]
        self.assertEqual(plan_route(graph, [.01, -.005], max_snap_distance=.1)["reason"], "ambiguous_start")
        plan = plan_route(graph, [.01, -.005], max_snap_distance=.1,
                          previous_projection=previous, max_network_distance=.2)
        self.assertTrue(plan["reachable"], plan)
        self.assertEqual(plan["start_projection"]["association"], "bounded_previous_projection")

    def test_previous_projection_cannot_bridge_missing_edges_or_expand_snap(self):
        graph = build_walked_graph([[0, 0], [1, 0], [0, .1], [1, .1]], [0, .5, 10, 10.5])
        previous = plan_route(graph, [.1, .1])["start_projection"]
        too_far = plan_route(graph, [.9, .05], previous_projection=previous, max_network_distance=.1)
        self.assertEqual(too_far["reason"], "ambiguous_start")
        stale = dict(previous, edge_id="missing", node_id="missing")
        self.assertEqual(plan_route(graph, [.1, .05], previous_projection=stale,
                                    max_network_distance=1)["reason"], "ambiguous_start")
        self.assertEqual(plan_route(graph, [.1, 4], previous_projection=previous,
                                    max_network_distance=10)["reason"], "off_network_start")

    def test_previous_start_projection_cannot_resolve_an_ambiguous_goal(self):
        graph = build_walked_graph([[0, 0], [1, 0], [0, .1], [1, .1]], [0, .5, 10, 10.5])
        previous = plan_route(graph, [.1, .1])["start_projection"]
        plan = plan_route(graph, [.2, .1], goal_xy=[.5, .05], previous_projection=previous,
                          max_network_distance=1)
        self.assertFalse(plan["reachable"])
        self.assertEqual(plan["reason"], "ambiguous_goal")

    def test_malformed_previous_projection_retains_ambiguity(self):
        graph = build_walked_graph([[0, 0], [1, 0], [0, .1], [1, .1]], [0, .5, 10, 10.5])
        for previous in ({"xy": {}, "node_id": "n0"}, {"xy": [0, 0], "node_id": []}, []):
            with self.subTest(previous=previous):
                plan = plan_route(graph, [.5, .05], previous_projection=previous, max_network_distance=1)
                self.assertEqual(plan["reason"], "ambiguous_start")

    def test_automatic_junctions_can_be_disabled(self):
        graph = self.crossing(auto_junctions=False, landmark_ids=[[1, 2, 3]] * 10)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertTrue(graph["junction_candidates"])
        self.assertTrue(all(not c["accepted"] for c in graph["junction_candidates"]))

    def test_crossing_with_disjoint_landmarks_is_not_a_junction(self):
        graph = self.crossing(landmark_ids=[[1, 2, 3]] * 5 + [[4, 5, 6]] * 5)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertTrue(any(c["reason"] == "insufficient_shared_landmarks" for c in graph["junction_candidates"]))

    def test_crossing_on_different_levels_is_not_a_junction(self):
        graph = self.crossing(heights=[0] * 5 + [5] * 5, landmark_ids=[[1, 2, 3]] * 10)
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])
        self.assertTrue(any(c["reason"] == "height_mismatch" for c in graph["junction_candidates"]))

    def test_off_network_position_is_rejected(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0]], [0, .5, 1])
        plan = plan_route(graph, [1, 4], max_snap_distance=.5)
        self.assertFalse(plan["reachable"])
        self.assertEqual(plan["reason"], "off_network_start")
        self.assertEqual(plan["path_relative_xy"], [])

    def test_corner_is_kept_and_start_projects_inside_observed_edge(self):
        graph = build_walked_graph([[0, 0], [1, 0], [1, 1]], [0, .5, 1])
        plan = plan_route(graph, [.25, .01], max_snap_distance=.1)
        self.assertTrue(plan["reachable"])
        self.assertAlmostEqual(plan["cost"], 1.75)
        self.assertEqual(plan["path_relative_xy"], [[.25, 0.], [1., 0.], [1., 1.]])

    def test_same_edge_start_and_goal_use_only_the_requested_subsegment(self):
        graph = build_walked_graph([[0, 0], [2, 0]], [0, .5])
        plan = plan_route(graph, [.5, 0], goal_xy=[1.5, 0])
        self.assertTrue(plan["reachable"])
        self.assertEqual(plan["path_relative_xy"], [[.5, 0.], [1.5, 0.]])
        self.assertAlmostEqual(plan["cost"], 1)

    def test_selected_timestamp_pins_the_recorded_visit(self):
        graph = build_walked_graph([[0, 0], [1, 0], [0, .1], [1, .1]], [0, .5, 10, 10.5])
        self.assertFalse(plan_route(graph, current_time_s=.5)["reachable"])
        self.assertTrue(plan_route(graph, current_time_s=10)["reachable"])
        self.assertEqual(plan_route(graph, current_time_s=5)["reason"], "timestamp_not_recorded")

    def test_goal_pose_is_a_successful_singleton_arrival(self):
        graph = build_walked_graph([[0, 0], [1, 0]], [0, .5])
        plan = plan_route(graph, current_time_s=.5)
        self.assertTrue(plan["reachable"])
        self.assertEqual(plan["path_relative_xy"], [[1., 0.]])
        self.assertEqual(plan["cost"], 0)

    def test_default_goal_is_last_valid_pose_and_invalid_sample_breaks_path(self):
        graph = build_walked_graph([[0, 0], [1, 0], [2, 0], [math.nan, 0]], [0, .2, .4, .6],
                                   valid=[True, False, True, True])
        self.assertEqual(graph["default_goal_node_id"], "n2")
        self.assertFalse(plan_route(graph, current_time_s=0)["reachable"])


if __name__ == "__main__":
    unittest.main()
