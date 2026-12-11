"""Different reference lenses must never choose the query's calibration."""
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from builder import orb_builder, supplement, route_plane
from tracker import navigation_assets, online
from tracker.orb_landmarks import AnchorMatcher
from tracker.refill import RefillBank
from tracker.supplemental_sift import SupplementalMatcher
from phone_pair_tools.navigation_session import session_key


def camera(ident=1, focal=800, width=960, height=540):
    return pc.Camera(camera_id=ident, model="SIMPLE_PINHOLE", width=width,
                     height=height, params=[focal, width / 2, height / 2])


def write_cameras(path, cameras):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "cameras.bin").open("wb") as out:
        out.write(struct.pack("<Q", len(cameras)))
        for cam in cameras:
            out.write(struct.pack("<IiQQ", cam.camera_id, 0, cam.width, cam.height))
            out.write(np.asarray(cam.params, dtype="<f8").tobytes())


def write_prior(path, focal=1600, width=1920, height=1080):
    path.write_text(json.dumps(dict(model="SIMPLE_PINHOLE", width=width, height=height,
                                   params=[focal, width / 2, height / 2],
                                   provenance={"kind": "pre-holdout fixed prior"})), encoding="utf-8")


class QueryCalibrationTests(unittest.TestCase):
    def test_multicamera_requires_explicit_prior_and_scales_it_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "sparse/0"
            write_cameras(model, [camera(1, 500), camera(2, 1100)])
            with self.assertRaisesRegex(ValueError, "query|查询"):
                navigation_assets.resolve_query_camera(model)
            write_prior(root / "query_camera.json")
            result = navigation_assets.resolve_query_camera(model)
            self.assertEqual((result.width, result.height), (960, 540))
            np.testing.assert_allclose(result.params, [800, 480, 270])
            explicit = root / "explicit.json"
            write_prior(explicit, focal=1800)
            result = navigation_assets.resolve_query_camera(model, explicit)
            np.testing.assert_allclose(result.params, [900, 480, 270])

    def test_single_camera_default_is_unchanged_and_bad_prior_is_not_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "sparse/0"
            write_cameras(model, [camera(7, 733)])
            result = navigation_assets.resolve_query_camera(model)
            self.assertEqual(result.camera_id, 7)
            np.testing.assert_array_equal(result.params, [733, 480, 270])
            write_prior(root / "query_camera.json", width=1440, height=1080)
            with self.assertRaisesRegex(ValueError, "aspect|画幅|比例"):
                navigation_assets.resolve_query_camera(model)

    def test_native_matcher_receives_query_camera_without_reading_reference_camera(self):
        query = camera(99, 800)
        with patch.object(online, "load_sift_cache", return_value=(np.zeros((0, 3)), None, None, [])), \
             patch.object(online.NativeMatcher, "read_view_poses", return_value=None), \
             patch.object(navigation_assets, "read_model_camera", side_effect=AssertionError("reference K read")):
            matcher = online.NativeMatcher(Path("unused"), Path("unused"), camera=query)
        self.assertIs(matcher.camera, query)

    def test_resident_resources_forward_one_query_camera_to_every_consumer(self):
        query = camera(99, 800)
        processes = []
        def process(**kwargs):
            processes.append(kwargs)
            return SimpleNamespace(start=lambda: None)
        context = SimpleNamespace(Queue=lambda **kw: object(), Process=process)
        args = SimpleNamespace(map=Path("unused"), model=Path("unused"), refill=Path("refill"),
                               mode="both", bank=Path("orb"), relocalization_bank=Path("supplement"),
                               query_calibration=Path("explicit.json"))
        with patch.object(online, "resolve_query_camera", return_value=query) as resolve, \
             patch.object(online.mp, "get_context", return_value=context), \
             patch.object(online, "CameraFeed") as feed, \
             patch("tracker.refill.RefillBank") as refill, \
             patch.object(online, "receive", return_value=("ready",)), \
             patch.object(online, "stop_worker"):
            with online.tracker_resources(args) as resources:
                self.assertIs(resources[0], query)
        resolve.assert_called_once_with(args.model, args.query_calibration, map_dir=args.map)
        refill.assert_called_once_with(args.refill, camera=query)
        self.assertIs(feed.call_args.args[1], query)
        self.assertEqual(len(processes), 3)
        self.assertTrue(all(row["args"][-1] is query for row in processes))

    def test_query_prior_changes_session_identity_even_with_same_size_and_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            viewer = folder / "app/server.py"
            viewer.parent.mkdir()
            viewer.write_text("viewer")
            (viewer.parent / "index.html").write_text("html")
            (folder / "frozen.json").write_text("{}")
            ref = SimpleNamespace(bank=folder/"orb", background=folder/"background", coordinates=folder/"coords",
                                  directory=folder, extra_args=(), mode="both")
            prior = folder / "query_camera.json"
            write_prior(prior, focal=1600)
            first = session_key(ref, viewer)
            stamp = prior.stat().st_mtime_ns
            write_prior(prior, focal=1800)
            import os
            os.utime(prior, ns=(stamp, stamp))
            self.assertNotEqual(first, session_key(ref, viewer))


class ReferenceCalibrationTests(unittest.TestCase):
    def test_vertical_line_rays_use_each_reference_camera(self):
        rotation = cv2.Rodrigues(np.array([.22, .05, .06]))[0]
        cameras = [camera(1, 500), camera(2, 1100)]
        world_up = np.array([0., -1., 0.])
        rng = np.random.default_rng(22)
        bottom = np.column_stack((rng.uniform(-1.1, 1.1, 40), np.full(40, .7), rng.uniform(4, 7, 40)))
        top = bottom + world_up * 1.4
        detected = []
        for cam in cameras:
            # Line detector coordinates are half-size; estimator adds its existing
            # half-pixel offset before forming a camera ray.
            ends = np.column_stack((cam.img_from_cam(top @ rotation.T) - .5,
                                    cam.img_from_cam(bottom @ rotation.T) - .5))
            detected.append((ends / 2).astype(np.float32).reshape(-1, 1, 4))
        views = [dict(name="unused", up=-rotation[1], R=rotation, K=cameras[i//5].calibration_matrix())
                 for i in range(10)]
        def estimate(current_views):
            detector = SimpleNamespace(detect=lambda image: (next(lines),))
            lines = iter(detected)
            with patch.object(route_plane.cv2, "createLineSegmentDetector", return_value=detector), \
                 patch.object(route_plane.np, "fromfile", return_value=np.zeros(10, np.uint8)), \
                 patch.object(route_plane.cv2, "imdecode", return_value=np.zeros((540, 960), np.uint8)):
                return route_plane.upright_direction(current_views, Path("unused"))[0]
        actual = estimate(views)
        np.testing.assert_allclose(actual, world_up, atol=2e-6)
        wrong = estimate([dict(v, K=cameras[0].calibration_matrix()) for v in views])
        self.assertGreater(np.linalg.norm(wrong-world_up), .03)

    def test_orb_triangulates_measured_points_from_three_different_focals(self):
        # Physical cameras observe the same 3-D points; using camera 1's K for
        # cameras 2/3 changes the rays and rejects or corrupts these landmarks.
        rng = np.random.default_rng(4)
        world = np.column_stack((rng.uniform(-.5, .5, 20), rng.uniform(-.5, .5, 20),
                                 rng.uniform(4, 7, 20)))
        cams = {i: camera(i, f) for i, f in enumerate((500, 1100, 700), 1)}
        ims, extracted = {}, []
        for i, center_x in enumerate((-.8, 0., .8), 1):
            center = np.array([center_x, 0., 0.])
            pose = pc.Rigid3d(pc.Rotation3d(), -center)
            name = f"v{i}.jpg"
            im = SimpleNamespace(name=name, camera_id=i, has_pose=True,
                                 projection_center=lambda c=center: c,
                                 cam_from_world=lambda p=pose: p,
                                 get_observation_point2D_idxs=lambda: [])
            ims[i] = im
            xy = cams[i].img_from_cam(world - center).astype(np.float32)
            extracted.append((xy, np.arange(20 * 32, dtype=np.uint8).reshape(20, 32), np.ones(8)))
        rec = SimpleNamespace(cameras=cams, images=ims)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for im in ims.values():
                cv2.imwrite(str(folder / im.name), np.zeros((540, 960), np.uint8))
            bank = folder / "orb.npz"
            pairs = (np.arange(20), np.arange(20))
            with patch.object(orb_builder.pc, "Reconstruction", return_value=rec), \
                 patch.object(orb_builder, "extract", side_effect=extracted), \
                 patch.object(orb_builder, "pair_indices", return_value=pairs):
                orb_builder.build(folder, folder, bank,
                                  source_frames={im.name: i * 10 for i, im in ims.items()},
                                  source_by_name={im.name: "walk" for im in ims.values()})
            with np.load(bank) as data:
                self.assertEqual(len(data["xyz"]), 60)
                np.testing.assert_allclose(data["xyz"], np.tile(world, (3, 1)), atol=2e-5)
                np.testing.assert_array_equal(data["camera_ids"], [1, 2, 3])

    def test_supplement_sampling_keeps_all_camera_groups(self):
        ims = {i: SimpleNamespace(name=f"v{i}.jpg", camera_id=i, has_pose=True,
                                  cam_from_world=lambda: pc.Rigid3d()) for i in (1, 2)}
        rec = SimpleNamespace(images=ims, cameras={i: camera(i) for i in ims})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (folder / "frames.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=["name", "source_id", "time"])
                writer.writeheader()
                writer.writerows(dict(name=im.name, source_id=i, time=0) for i, im in ims.items())
            views = supplement._sample_views(folder, rec)
            self.assertEqual({im.camera_id for im in views}, {1, 2})


class MatcherQueryTests(unittest.TestCase):
    def test_orb_pnp_uses_query_k_not_bank_k(self):
        count = 20
        xy = np.column_stack((np.tile([80., 300., 600., 880.], 5), np.repeat(np.linspace(50, 490, 5), 4)))
        world = np.column_stack(((xy - [480, 270]) / 800 * 5, np.full(count, 5.)))
        arrays = dict(xyz=world, desc=np.zeros((count, 32), np.uint8), keys=np.ones((1, 8)),
                      offsets=np.array([0, count]), K=camera(1, 500).calibration_matrix(), frames=np.array([0]))
        index = SimpleNamespace(knnSearch=lambda *a, **k: (
            np.column_stack((np.arange(count), (np.arange(count) + 1) % count)), np.tile([1, 100], (count, 1))))
        query = camera(99, 800)
        with patch("tracker.orb_landmarks.read_bank_arrays", return_value=arrays):
            matcher = AnchorMatcher(Path("unused"), camera=query)
        with patch("tracker.orb_landmarks.extract", return_value=(xy, arrays["desc"], np.ones(8))), \
             patch("tracker.orb_landmarks.cv2.flann_Index", return_value=index), \
             patch("tracker.orb_landmarks.cv2.solvePnPRansac", wraps=cv2.solvePnPRansac) as solve:
            result = matcher.locate(np.zeros((540, 960), np.uint8))
        self.assertGreaterEqual(len(result), 17)
        np.testing.assert_array_equal(solve.call_args.args[2], query.calibration_matrix())
        # With one old bank and no override, the same calibrated geometry gives
        # the same observations as the explicit camera path.
        arrays["K"] = query.calibration_matrix()
        with patch("tracker.orb_landmarks.read_bank_arrays", return_value=arrays):
            legacy = AnchorMatcher(Path("unused"))
        with patch("tracker.orb_landmarks.extract", return_value=(xy, arrays["desc"], np.ones(8))), \
             patch("tracker.orb_landmarks.cv2.flann_Index", return_value=index):
            np.testing.assert_array_equal(legacy.locate(np.zeros((540,960),np.uint8)), result)

    def test_refill_initial_projection_uses_query_k_with_existing_half_pixel_convention(self):
        count = 20
        world = np.column_stack((np.linspace(-1, 1, count), np.linspace(-.4, .4, count), np.full(count, 5.)))
        expected = (camera(99, 800).img_from_cam(world) * .5 - .5).astype(np.float32)
        arrays = dict(images=np.zeros((1, 270, 480), np.uint8), uv=expected[None], xyz=world[None],
                      counts=np.array([count]), K=camera(1, 500).calibration_matrix())
        with patch("tracker.refill.read_bank_arrays", return_value=arrays):
            bank = RefillBank(Path("unused"), camera=camera(99, 800))
        calls = []
        def flow(a, b, uv, initial, **kwargs):
            calls.append(initial.copy())
            return initial, np.zeros((count, 1), np.uint8), np.zeros((count, 1), np.float32)
        with patch("tracker.refill.cv2.calcOpticalFlowPyrLK", side_effect=flow):
            bank._match_reference(np.zeros((270, 480), np.uint8), np.zeros(3), np.eye(3), 0)
        np.testing.assert_allclose(calls[0], expected)

    def test_refill_rejects_mismatched_query_canvas(self):
        arrays = dict(images=np.zeros((1,270,480),np.uint8), K=np.eye(3))
        with patch("tracker.refill.read_bank_arrays", return_value=arrays):
            with self.assertRaisesRegex(ValueError, "canvas"):
                RefillBank(Path("unused"), camera=camera(width=1280,height=720))

    def test_supplement_reference_k_does_not_override_or_reject_query_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "frozen.json").write_bytes(b"{}")
            bank = folder / "supplement.npz"
            np.savez(bank, K=camera(1,500).calibration_matrix(),
                     frozen_sha256=np.array(hashlib.sha256(b"{}").hexdigest()),
                     xyz=np.arange(60).reshape(20,3), desc=np.ones((20,128),np.uint8))
            query = camera(99,800)
            with patch("tracker.supplemental_sift.supplemental_trees", return_value=None), \
                 patch("tracker.supplemental_sift.p.Sift"):
                matcher = SupplementalMatcher(bank, folder, query)
            self.assertIs(matcher.camera, query)


if __name__ == "__main__":
    unittest.main()
