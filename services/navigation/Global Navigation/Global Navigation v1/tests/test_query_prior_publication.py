"""Portable map export preserves an independent query prior verbatim."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from builder.publish_map import export_runtime_map
from builder.sift_cache import portable_source_manifest
from phone_pair_tools.sift_cache import cache_key
from tracker.navigation_assets import resolve_query_camera


class QueryPriorPublicationTests(unittest.TestCase):
    def export_fixture(self, root, *, with_prior):
        build = root / "build"
        model = build / "sparse/0"
        model.mkdir(parents=True)
        with (model / "cameras.bin").open("wb") as out:
            out.write(struct.pack("<Q", 2 if with_prior else 1))
            for ident, focal in ([(1, 500.), (2, 1100.)] if with_prior else [(1, 800.)]):
                out.write(struct.pack("<IiQQ3d", ident, 0, 960, 540, focal, 480., 270.))
        (model / "images.bin").write_bytes(struct.pack("<Q", 0))
        (model / "points3D.bin").write_bytes(struct.pack("<Q", 0))
        (build / "database.db").write_bytes(b"fixture feature provenance")
        (build / "frozen.json").write_bytes(b"{}")
        for name in ("orb_global.npz", "refill_bank.npz"):
            np.savez(build / name, xyz=np.zeros((0,3)))
        (build / "reference.png").write_bytes(b"fixture rendered background")
        (build / "coordinates.json").write_bytes(b"{}")
        prior = (b'{\n  "model": "SIMPLE_PINHOLE", "width": 960, "height": 540,\n'
                 b'  "params": [800, 480, 270], "provenance": {"kind": "pre-holdout prior"}\n}\n')
        if with_prior:
            (build / "query_camera.json").write_bytes(prior)
        sift = root / "sift-index"
        sift.mkdir()
        for name in ("world", "global", "views", "ids", "offsets"):
            np.save(sift / (name + ".npy"), np.zeros(1))
        (sift / "trees.flann").write_bytes(b"fixture native index")
        sources = portable_source_manifest(build)
        key = cache_key({name: stats[:2] for name,stats in sources.items()},
                        hashlib.sha256((build / "frozen.json").read_bytes()).hexdigest())
        (sift / "index.json").write_text(json.dumps({"key":key}), encoding="utf-8")
        destination = root / "runtime"
        export_runtime_map(build, destination, sift_index=sift)
        self.assertEqual((destination / "sift/index.json").read_bytes(), (sift / "index.json").read_bytes())
        return destination, prior

    def test_multicamera_export_preserves_query_prior_bytes_and_default_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, prior = self.export_fixture(Path(tmp), with_prior=True)
            self.assertEqual((runtime / "query_camera.json").read_bytes(), prior)
            camera = resolve_query_camera(runtime / "sparse/0")
            np.testing.assert_array_equal(camera.params, [800,480,270])

    def test_legacy_single_camera_export_does_not_invent_a_prior(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, _ = self.export_fixture(Path(tmp), with_prior=False)
            self.assertFalse((runtime / "query_camera.json").exists())
            camera = resolve_query_camera(runtime / "sparse/0")
            np.testing.assert_array_equal(camera.params, [800,480,270])


if __name__ == "__main__":
    unittest.main()
