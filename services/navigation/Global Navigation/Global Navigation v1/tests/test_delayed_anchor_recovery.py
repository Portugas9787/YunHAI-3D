import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pycolmap as p


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from tracker import online


class DelayedAnchorRecoveryTests(unittest.TestCase):
    def test_history_retains_late_anchor_by_source_time(self):
        history = online.AnchorFrameHistory(1 / 60)
        image = np.zeros((6, 8), dtype=np.uint8)
        for i in range(169):
            history.append((i, i / 60, image))
        self.assertEqual(len(history.since(0)), 169)
        self.assertEqual(history.since(167)[-1][0], 168)
        for i in range(169, 251):
            history.append((i, i / 60, image))
        self.assertEqual(history.since(0), [])

    def test_catch_up_is_bounded_and_reaches_latest_measured_frame(self):
        tracks = np.zeros((19, 5))
        frames = [(i, i / 60, i) for i in range(15)]
        bridge = online.DelayedAnchor('map extra SIFT', frames, tracks)

        def measure(_source, target, observed):
            moved = observed.copy()
            moved[:, 0] = target
            return moved

        with patch.object(online, 'track', side_effect=measure) as flow:
            self.assertEqual(bridge.advance(max_steps=3, budget_s=1), 'pending')
            self.assertEqual(flow.call_count, 3)
            bridge.append((15, .25, 15))
            self.assertEqual(bridge.advance(max_steps=20, budget_s=1), 'ready')
        np.testing.assert_equal(bridge.tracks[:, 0], 15)
        self.assertEqual(bridge.frames[0][0], 15)

    def test_late_observations_require_independent_geometry(self):
        tracks = np.zeros((19, 5))
        expected = ({'cx': 1.}, tracks)
        with patch.object(online, 'pose', return_value=expected), patch.object(
            online, 'split_support', return_value=False
        ) as verify:
            measured, _ = online.solve_delayed_anchor(None, tracks, np.empty((0, 5)), None)
        self.assertIsNone(measured)
        verify.assert_called_once()

    def test_delayed_anchor_solves_pose_from_lightly_moving_current_pixels(self):
        rng = np.random.default_rng(27)
        camera = p.Camera(model='SIMPLE_PINHOLE', width=640, height=480, params=[500, 320, 240])
        half_pixels = np.array([(x,y) for x in range(37,285,29) for y in range(31,211,24)])
        pixels = (half_pixels+.5)*2
        depth = rng.uniform(3., 6., len(pixels))
        points = np.column_stack(((pixels-[320,240])*depth[:,None]/500, depth))
        patterns = rng.integers(30, 223, size=(len(pixels),9,9), dtype=np.uint8)
        frames = []
        center = np.array([.08, .035, 0.])
        for i in range(5):
            current = camera.img_from_cam(points-center*i/4)
            half = np.rint(current*.5-.5).astype(int)
            image = np.zeros((240,320), dtype=np.uint8)
            for (x,y), pattern in zip(half,patterns):
                image[y-4:y+5,x-4:x+5] = pattern
            frames.append((i, i/60, image))
        bridge = online.DelayedAnchor('SIFT', frames, np.column_stack((pixels, points)))
        self.assertEqual(bridge.advance(max_steps=8, budget_s=1), 'ready')
        recovered, _ = online.solve_delayed_anchor(camera, bridge.tracks, np.empty((0,5)), None)
        self.assertIsNotNone(recovered)
        np.testing.assert_allclose([recovered[k] for k in ('cx','cy','cz')], center, atol=.015)
