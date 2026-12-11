"""A compiled static network must preserve the scalar planner's decisions."""
import copy
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from phone_pair_tools import global_graph as gg


class PreparedGraphTests(unittest.TestCase):
    def prepare(self, graph):
        self.assertTrue(callable(getattr(gg, 'prepare_route_graph', None)),
                        'Static runtime graphs need an explicit reusable routing snapshot')
        return gg.prepare_route_graph(graph)

    def test_snapshot_avoids_projecting_remote_edges(self):
        graph=gg.build_walked_graph([[i,0] for i in range(101)], [i*.2 for i in range(101)],auto_junctions=False)
        prepared=self.prepare(graph)
        expected=gg.plan_route(graph,[.25,.01],max_snap_distance=.1)
        with patch.object(gg,'_project',wraps=gg._project) as project:
            actual=gg.plan_route(prepared,[.25,.01],max_snap_distance=.1)
        self.assertEqual(actual,expected)
        self.assertLess(project.call_count,5)

    def test_input_and_returned_projection_cannot_corrupt_snapshot(self):
        graph=gg.build_walked_graph([[0,0],[1,0],[2,0]],[0,.2,.4])
        prepared=self.prepare(graph)
        expected=gg.plan_route(graph,current_time_s=0)
        returned=gg.plan_route(prepared,current_time_s=0)
        returned['start_projection']['xy'][0]=99
        returned['goal_projection']['xy'][0]=99
        graph['nodes'][0]['xy'][0]=10
        graph['edges'].clear()
        self.assertEqual(gg.plan_route(prepared,current_time_s=0),expected)
        self.assertEqual(gg.plan_route(graph,current_time_s=0)['reason'],'disconnected')

    def test_many_virtual_start_and_goal_edges_never_leak_between_calls(self):
        graph=gg.build_walked_graph([[0,0],[1,0],[1,1],[2,1]],[0,.2,.4,.6])
        before=copy.deepcopy(graph);prepared=self.prepare(graph)
        cases=[dict(current_xy=[.25,0],goal_xy=[.8,0]),dict(current_xy=[1,.3],goal_xy=[1.4,1]),
               dict(current_xy=[1.8,1]),dict(current_time_s=0),dict(current_xy=[20,20])]
        for _ in range(4):
            for args in cases:self.assertEqual(gg.plan_route(prepared,**args),gg.plan_route(graph,**args))
        self.assertEqual(graph,before)

    def test_snap_and_height_boundaries_use_original_scalar_decision(self):
        graph=gg.build_walked_graph([[0,0],[1,0],[2,0]],[0,.2,.4],heights=[0,0,0],height_tolerance=.1)
        prepared=self.prepare(graph);epsilon=graph['config']['typical_step']*1e-8
        for y in [0,.1,math.nextafter(.1+epsilon,0),.1+epsilon,math.nextafter(.1+epsilon,1),.2]:
            for height in [None,.1,math.nextafter(.1,1)]:
                with self.subTest(y=y,height=height):
                    args=dict(current_xy=[.4,y],max_snap_distance=.1,current_height=height)
                    self.assertEqual(gg.plan_route(prepared,**args),gg.plan_route(graph,**args))

    def test_parallel_ties_history_budget_and_ambiguous_goal_are_identical(self):
        graph=gg.build_walked_graph([[0,0],[1,0],[2,0],[0,.1],[1,.1],[2,.1]],[0,.5,1,10,10.5,11])
        prepared=self.prepare(graph)
        prior=gg.plan_route(graph,[.4,0],goal_node_id='n2')['start_projection']
        for budget in [None,.01,.15,5]:
            args=dict(current_xy=[.5,.05],goal_node_id='n2')
            if budget is not None:args.update(previous_projection=prior,max_network_distance=budget)
            self.assertEqual(gg.plan_route(prepared,**args),gg.plan_route(graph,**args))
        args=dict(current_xy=[.4,0],goal_xy=[.5,.05],previous_projection=prior,max_network_distance=1)
        self.assertEqual(gg.plan_route(prepared,**args),gg.plan_route(graph,**args))

    def test_observed_junction_and_disconnected_isolated_pose_are_identical(self):
        graph=gg.build_walked_graph([[-1,0],[1,0],[0,-1],[0,1],[10,10]],[0,.5,10,10.5,20],landmark_ids=[[1,2,3]]*5)
        prepared=self.prepare(graph)
        for point in [[-.4,0],[0,0],[0,.4],[10,10]]:
            for goal in ['n3','n4']:
                self.assertEqual(gg.plan_route(prepared,point,goal_node_id=goal),gg.plan_route(graph,point,goal_node_id=goal))


if __name__=='__main__':unittest.main()
