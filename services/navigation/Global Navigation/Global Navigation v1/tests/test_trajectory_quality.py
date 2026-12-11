"""Continuity checks must be scale independent and resist more than one outlier."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from builder.trajectory_quality import trajectory_diagnostics, require_continuous_trajectory


def recording(positions, source=0, times=None):
    records, images = [], {}
    for index, position in enumerate(positions):
        name = f"s{source}_{index:04d}.jpg"
        records.append((name, index, index / 10. if times is None else times[index],
                        f"source-{source}.mp4", source))
        images[name] = SimpleNamespace(name=name, has_pose=True,
                                       projection_center=lambda p=position: np.asarray(p, float))
    return records, images


class TrajectoryQualityTests(unittest.TestCase):
    def setUp(self):
        self.smooth = np.column_stack([np.linspace(0., 1., 101), np.zeros((101, 2))])

    def test_smooth_walk_accepts_arbitrary_uniform_scale(self):
        for scale in (.001, 1., 1000.):
            records, images = recording(self.smooth * scale)
            quality = trajectory_diagnostics(SimpleNamespace(images=images), records)
            require_continuous_trajectory(quality)
            self.assertTrue(quality["usable_continuity"])

    def test_two_jumps_cannot_inflate_their_own_acceptance_threshold(self):
        positions = self.smooth.copy()
        positions[30:70, 0] += 10.
        records, images = recording(positions)
        quality = trajectory_diagnostics(SimpleNamespace(images=images), records)
        self.assertEqual(quality["severe_jump_count"], 2)
        with self.assertRaisesRegex(ValueError, "discontinuities"):
            require_continuous_trajectory(quality)

    def test_unequal_sampling_does_not_hide_an_abrupt_jump(self):
        # Long ordinary intervals raise distance P95 without raising speed P95.
        times = np.r_[0., np.cumsum([.2] * 80 + [2.] * 20)]
        positions = np.column_stack([times, np.zeros((len(times), 2))])
        positions[30:, 0] += 5.
        for scale in (.001, 1., 1000.):
            with self.subTest(scale=scale):
                records, images = recording(positions * scale, times=times)
                quality = trajectory_diagnostics(SimpleNamespace(images=images), records)
                self.assertEqual(quality["severe_jump_count"], 1)
                self.assertEqual(quality["severe_jump_start_times_s"], [times[29]])
                with self.assertRaisesRegex(ValueError, "discontinuities"):
                    require_continuous_trajectory(quality)

    def test_normal_walk_with_unequal_sampling_remains_accepted(self):
        times = np.r_[0., np.cumsum([.2] * 80 + [2.] * 20)]
        positions = np.column_stack([times, np.zeros((len(times), 2))])
        records, images = recording(positions, times=times)
        quality = trajectory_diagnostics(SimpleNamespace(images=images), records)
        require_continuous_trajectory(quality)
        self.assertEqual(quality["severe_jump_count"], 0)

    def test_sustained_faster_walking_block_remains_accepted(self):
        steps = np.full(100, .01)
        steps[40:60] = .15
        positions = np.column_stack([np.r_[0., np.cumsum(steps)], np.zeros((101, 2))])
        records, images = recording(positions)
        quality = trajectory_diagnostics(SimpleNamespace(images=images), records)
        require_continuous_trajectory(quality)
        self.assertEqual(quality["severe_jump_count"], 0)

    def test_tiny_displacement_at_short_interval_is_not_a_severe_jump(self):
        intervals = np.full(100, .1)
        intervals[29] = .0001
        records, images = recording(self.smooth, times=np.r_[0., np.cumsum(intervals)])
        quality = trajectory_diagnostics(SimpleNamespace(images=images), records)
        require_continuous_trajectory(quality)
        self.assertEqual(quality["severe_jump_count"], 0)

    def test_recording_timestamps_are_audited_independently(self):
        left, left_images = recording(self.smooth, 0)
        right, right_images = recording(self.smooth + 100., 1)
        quality = trajectory_diagnostics(SimpleNamespace(images=left_images | right_images), left + right)
        require_continuous_trajectory(quality)
        self.assertEqual(set(quality["per_source"]), {"0", "1"})


if __name__ == "__main__":
    unittest.main()
