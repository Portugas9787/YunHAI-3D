import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'experiments' / 'compare_holdout_replays_20261204.py'
spec = importlib.util.spec_from_file_location('compare_replays', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class GuideCoverageTests(unittest.TestCase):
    def test_missing_frames_do_not_inherit_guidance(self):
        rows = [{'frame': i, 'time': i / 30} for i in range(4)]
        events = [dict(event='pose', frame=i, time=i/30, guide={'state': 'guiding'}) for i in (0, 3)]
        result = module.guide_coverage(rows, events, 4/30, .05)
        self.assertAlmostEqual(result['coverage_seconds']['guiding'], 2/30)
        self.assertAlmostEqual(result['coverage_seconds']['unobserved'], 2/30)
        self.assertAlmostEqual(sum(result['coverage_seconds'].values()), 4/30)

    def test_leading_sparse_and_trailing_support_are_capped(self):
        rows = [dict(frame=0, time=.2), dict(frame=1, time=.8)]
        events = [dict(event='pose', frame=0, time=.2, guide={'state': 'off_network'}),
                  dict(event='pose', frame=1, time=.8, guide={'state': 'heading_only'})]
        result = module.guide_coverage(rows, events, 1., .05)
        self.assertAlmostEqual(result['coverage_seconds']['off_network'], .05)
        self.assertAlmostEqual(result['coverage_seconds']['heading_only'], .05)
        self.assertAlmostEqual(result['coverage_seconds']['unobserved'], .9)

    def test_event_index_and_state_must_be_explicit(self):
        rows = [dict(frame=0, time=0), dict(frame=1, time=.1)]
        event = dict(event='pose', frame=1, time=.1, guide={'state': 'lost'})
        for events in ([event, event], [dict(event, time=.2)], [dict(event, guide={})]):
            with self.assertRaises(ValueError):
                module.guide_coverage(rows, events, .2, .05)

    def test_time_bins_partition_full_duration(self):
        rows = [dict(frame=0, time=9.99), dict(frame=1, time=10.02)]
        events = [dict(event='pose', frame=0, time=9.99, guide={'state': 'guiding'})]
        result = module.guide_coverage(rows, events, 10.05, .05)
        self.assertAlmostEqual(result['blocks_10s'][0]['coverage_seconds']['guiding'], .01)
        self.assertAlmostEqual(result['blocks_10s'][1]['coverage_seconds']['guiding'], .02)
        self.assertAlmostEqual(sum(sum(b['coverage_seconds'].values()) for b in result['blocks_10s']), 10.05)


if __name__ == '__main__':
    unittest.main()
