import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from phone_pair_tools.navigation_continuity import NavigationContinuity
from phone_pair_tools.route_guidance import RouteGuidance
import server


class ReviewedChannelContinuityTests(unittest.TestCase):
    def seed(self):
        plan = dict(reachable=True, reason='ok', path_relative_xy=[[100., 0.], [100., 100.]],
                    chosen_edges=['road'], goal_node_id='goal')
        guide = RouteGuidance(dict(plan, cell_width_new_map_units=1.))
        cue = guide.update(0., [100., 0.], [0., 1.])
        c = NavigationContinuity(cell_width=1., max_position_step=2.)
        out = c.update(0., cue, [0., 0.], [0., 1.], plan=plan, route_controller=guide,
                       plan_changed=True, controller_xy=[100., 0.])
        self.assertEqual(out['mode'], 'confirmed')
        failure = dict(reachable=False, reason='off_network_start', path_relative_xy=[], goal_node_id='goal')
        return c, failure

    def test_continued_course_uses_mapped_position_but_keeps_raw_measurement(self):
        c, failure = self.seed()
        out = c.update(.1, {'state': 'off_network'}, [0., .1], [0., 1.],
                       plan=failure, controller_xy=[100., .1])
        self.assertEqual(out['mode'], 'continued')
        self.assertEqual(out['guide']['instruction'], 'straight')
        self.assertEqual(c.last_xy.tolist(), [0., .1])
        self.assertNotIn('xy', out)

    def test_canonical_position_cannot_hide_raw_position_jump(self):
        c, failure = self.seed()
        out = c.update(.1, {'state': 'off_network'}, [4., .1], [0., 1.],
                       plan=failure, controller_xy=[100., .1])
        self.assertEqual(out['mode'], 'held')
        self.assertIsNone(out['guide']['progress_fraction'])

    def test_missing_mapping_holds_cue_instead_of_using_raw_in_wrong_frame(self):
        c, failure = self.seed()
        out = c.update(.1, {'state': 'off_network'}, [0., .1], [0., 1.],
                       plan=failure, controller_xy=None)
        self.assertEqual(out['mode'], 'held')
        self.assertIsNone(out['guide']['progress_fraction'])

    def test_heading_only_uses_last_mapped_position_without_new_progress(self):
        c, _ = self.seed()
        out = c.update(.1, {'state': 'heading_only'}, None, [1., 0.], plan=None, controller_xy=None)
        self.assertEqual(out['mode'], 'continued')
        self.assertEqual(out['guide']['instruction'], 'left')
        self.assertIsNone(out['guide']['progress_fraction'])
        self.assertNotIn('xy', out)

    def test_position_without_heading_updates_the_private_controller_location(self):
        c, failure = self.seed()
        out = c.update(.1, {'state': 'no_heading'}, [0., 1.], None,
                       plan=failure, controller_xy=[100., 1.])
        self.assertEqual(out['mode'], 'continued')
        self.assertEqual(c.last_xy.tolist(), [0., 1.])
        self.assertEqual(c.last_controller_xy.tolist(), [100., 1.])
        out = c.update(.2, {'state': 'heading_only'}, None, [0., 1.],
                       plan=None, controller_xy=None)
        self.assertEqual(out['mode'], 'continued')
        self.assertIsNone(out['guide']['progress_fraction'])

    def test_missing_mapping_and_heading_cannot_publish_continued_progress(self):
        c, failure = self.seed()
        out = c.update(.1, {'state': 'no_heading'}, [0., .1], None,
                       plan=failure, controller_xy=None)
        self.assertNotEqual(out['mode'], 'continued')
        self.assertIsNone(out['guide'].get('progress_fraction'))

    def test_raw_segment_preserves_existing_continuation_when_road_matching_is_lost(self):
        plan = dict(reachable=True, reason='ok', path_relative_xy=[[0., 0.], [0., 100.]],
                    chosen_edges=['road'], goal_node_id='goal', guidance_frame_id='raw')
        guide = RouteGuidance(dict(plan, cell_width_new_map_units=1.))
        c = NavigationContinuity(cell_width=1., max_position_step=2.)
        c.update(0., guide.update(0., [0., 0.], [0., 1.]), [0., 0.], [0., 1.],
                 plan=plan, route_controller=guide, controller_xy=[0., 0.])
        failure = dict(reachable=False, reason='off_network_start', goal_node_id='goal')
        global_guide = SimpleNamespace(uses_reviewed_channels=True, controller_xy=None, plan=failure)
        kwargs = server.continuation_controller_arguments(global_guide, c)
        out = c.update(.1, {'state': 'off_network'}, [0., .1], [0., 1.], plan=failure, **kwargs)
        self.assertEqual(out['mode'], 'continued')
        del c.saved_plan['guidance_frame_id']  # A non-default goal uses the raw planner.
        self.assertEqual(server.continuation_controller_arguments(global_guide, c), {})
        c.saved_plan['guidance_frame_id'] = 'canonical'
        kwargs = server.continuation_controller_arguments(global_guide, c)
        self.assertEqual(kwargs, {'controller_xy': None})
        out = c.update(.2, {'state': 'off_network'}, [0., .2], [0., 1.], plan=failure, **kwargs)
        self.assertEqual(out['mode'], 'held')

    def test_raw_continuation_cannot_advance_past_its_segment_end(self):
        plan = dict(reachable=True, reason='ok', path_relative_xy=[[0., 4.5], [0., 5.]],
                    goal_node_id='goal', guidance_frame_id='raw', reviewed_channel_id='right')
        guide = RouteGuidance(dict(plan, cell_width_new_map_units=.1))
        c = NavigationContinuity(cell_width=.1, max_position_step=2.)
        cue = guide.update(0., [0., 4.5], [0., 1.])
        self.assertEqual(cue['state'], 'guiding')
        c.update(0., cue, [0., 4.5], [0., 1.], plan=plan, route_controller=guide)
        failure = dict(reachable=False, reason='off_network_start', goal_node_id='goal')
        global_guide = SimpleNamespace(uses_reviewed_channels=True, controller_xy=None, plan=failure)
        out = c.update(.1, {'state': 'off_network'}, [0., 4.99], [0., 1.], plan=failure,
                       **server.continuation_controller_arguments(global_guide, c))
        self.assertEqual(out['mode'], 'held')
        self.assertIsNone(out['guide']['progress_fraction'])


if __name__ == '__main__':
    unittest.main()
