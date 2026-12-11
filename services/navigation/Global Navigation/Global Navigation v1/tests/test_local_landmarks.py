import sys
import unittest
from pathlib import Path

import numpy as np
import pycolmap as p


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
from local_rgb_gap_probe import triangulate_local


class LocalLandmarkTests(unittest.TestCase):
    def setUp(self):
        self.camera = p.Camera(model='SIMPLE_PINHOLE', width=640, height=480, params=[500,320,240])
        self.world = np.array([[-.8,.4,4.], [.7,-.2,5.], [.15,.95,3.]])
        self.centers = np.array([[0.,0.,0.], [.17,.09,0.], [.35,.13,.02]])
        self.projections = np.array([np.column_stack((np.eye(3),-c)) for c in self.centers])

    def test_tracks_need_three_valid_map_views_and_small_reprojection(self):
        pixels = np.stack([self.camera.img_from_cam(self.world-c) for c in self.centers])
        pixels[1,1] += [12,12]
        pixels[2,2] = np.nan
        actual = triangulate_local(self.camera, self.projections, self.centers, pixels)
        np.testing.assert_allclose(actual[0], self.world[0], atol=1e-6)
        self.assertTrue(np.isnan(actual[1:]).all())

    def test_no_baseline_does_not_invent_depth(self):
        self.centers[:] = 0
        self.projections[:, :, 3] = 0
        pixels = np.stack([self.camera.img_from_cam(self.world)]*3)
        actual = triangulate_local(self.camera, self.projections, self.centers, pixels)
        self.assertTrue(np.isnan(actual).all())
