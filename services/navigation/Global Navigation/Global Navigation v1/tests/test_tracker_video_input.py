import sys
import unittest
from pathlib import Path

import av
import numpy as np
import pycolmap as p
from av.video.reformatter import VideoReformatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from tracker.online import decoder_threads, tracking_gray
from tracker.pose_estimation import pose


class TrackerVideoInputTests(unittest.TestCase):
    def test_high_rate_hevc_can_use_more_decode_workers(self):
        self.assertEqual(decoder_threads('hevc', 60, 16), 6)
        self.assertEqual(decoder_threads('hevc', 30, 16), 2)
        self.assertEqual(decoder_threads('hevc', 60, 4), 2)
        self.assertEqual(decoder_threads('h264', 60, 16), 2)

    def test_10_bit_luma_uses_legal_range_and_output_calibration(self):
        frame = av.VideoFrame(32, 16, 'yuv420p10le')
        frame.color_range = 1
        plane = frame.planes[0]
        storage = np.full((16, plane.line_size // 2), 128, dtype='<u2')
        storage[:, :8] = 32
        storage[:, 8:16] = 64
        storage[:, 16:24] = 502
        storage[:, 24:32] = 940
        plane.update(storage.tobytes())
        result = tracking_gray(frame, 16, 8, VideoReformatter())
        self.assertEqual(result.shape, (8, 16))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result[2, [2, 6, 10, 14]].tolist(), [0, 0, 128, 255])

    def test_tracking_refinement_uses_current_observations(self):
        rng = np.random.default_rng(7)
        camera = p.Camera(model='SIMPLE_PINHOLE', width=960, height=540, params=[700, 480, 270])
        xyz = rng.uniform([-1.4, -1., 3.], [1.4, 1., 5.], (90, 3))
        prior, _ = pose(camera, np.column_stack((camera.img_from_cam(xyz), xyz)))
        current = xyz - [.015, -.01, .02]
        uv = camera.img_from_cam(current)
        uv[:5] += [40, 20]
        measured, verified = pose(camera, np.column_stack((uv, xyz)), prior=prior)
        self.assertEqual(len(verified), 85)
        self.assertEqual(measured['method'], 'LK+map-PnP')
        np.testing.assert_allclose([measured[k] for k in ('cx','cy','cz')], [.015,-.01,.02], atol=.001)

    def test_tracking_can_recover_if_previous_pose_is_too_far(self):
        rng = np.random.default_rng(8)
        camera = p.Camera(model='SIMPLE_PINHOLE', width=960, height=540, params=[700, 480, 270])
        xyz = rng.uniform([-1.4, -1., 3.], [1.4, 1., 5.], (90, 3))
        uv = camera.img_from_cam(xyz)
        prior, _ = pose(camera, np.column_stack((uv, xyz)))
        prior['cx'] += 10
        measured, verified = pose(camera, np.column_stack((uv, xyz)), prior=prior)
        self.assertEqual(len(verified), 90)
        self.assertAlmostEqual(measured['cx'], 0., places=5)
