"""Small synthetic tests for the read-only all-recordings audit."""
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from audit_all_videos_20261203 import audit_model, read_manifest, render_report

PROJECTION = dict(basis=[[1, 0, 0], [0, 1, 0]], origin=[0, 0, 0],
                  up=[0, 0, 1], method="synthetic test frame")


def fake_model(specs, missing=()):
    records, images, tracks = [], {}, {}
    for sid, (positions, ids) in enumerate(specs):
        for i, position in enumerate(positions):
            name = f"s{sid}_{i}.jpg"
            records.append((name, i, i * .1, f"video{sid}.mp4", sid))
            if name in missing:
                continue
            image_id = len(images) + 1
            points = [SimpleNamespace(point3D_id=p, has_point3D=lambda: True) for p in ids]
            images[image_id] = SimpleNamespace(name=name, image_id=image_id, has_pose=True,
                projection_center=lambda p=position: np.asarray(p, dtype=float), points2D=points)
            for pid in ids:
                tracks.setdefault(pid, []).append(SimpleNamespace(image_id=image_id))
    points = {pid: SimpleNamespace(error=.5, track=SimpleNamespace(elements=track))
              for pid, track in tracks.items()}
    rec = SimpleNamespace(images=images, points3D=points,
                          compute_mean_reprojection_error=lambda: .5)
    return rec, records


class AllVideoAuditTests(unittest.TestCase):
    def test_missing_samples_and_raw_jump_are_retained_in_report_and_plot(self):
        positions = [[i * .01 + (10 if i >= 50 else 0), 0, 0] for i in range(101)]
        rec, records = fake_model([(positions, range(30))], missing={"s0_20.jpg"})
        report = audit_model(rec, records, projection=PROJECTION)
        source = report["sources"]["video0.mp4"]
        self.assertEqual((source["sampled"], source["registered"]), (101, 100))
        self.assertAlmostEqual(source["registration_rate"], 100 / 101)
        self.assertFalse(report["registration_complete"])
        self.assertEqual(source["missing_intervals"][0]["first_missing_name"], "s0_20.jpg")
        self.assertIn(4.9, source["quality"]["severe_jump_start_times_s"])
        self.assertTrue(any("severe_jump" in edge["flags"] for edge in source["segments"]))
        self.assertTrue(any("missing_samples" in edge["flags"] for edge in source["segments"]))
        self.assertEqual(max(p["xyz"][0] for p in source["poses"]), 11.)
        with TemporaryDirectory() as tmp:
            render_report(report, Path(tmp))
            self.assertTrue((Path(tmp) / "overview.png").is_file())
            image = np.asarray(Image.open(Path(tmp) / source["plot_file"]).convert("RGB"))
            self.assertTrue(np.any((image[:, :, 0] > 150) & (image[:, :, 1] < 90) & (image[:, :, 2] < 100)))

    def test_nearby_disjoint_tracks_are_not_claimed_as_confirmed_loops(self):
        rec, records = fake_model([([[0, 0, 0], [.1, 0, 0], [.2, 0, 0]], range(30)),
                                   ([[0, .02, 0], [.1, .02, 0], [.2, .02, 0]], range(30, 60))])
        report = audit_model(rec, records, projection=PROJECTION, loop_pairs=[("s0_1.jpg", "s1_1.jpg")])
        loop = next(c for c in report["loop_candidates"] if c["origin"] == "provided_pair")
        self.assertEqual(loop["evidence"]["direct_shared_points"], 0)
        self.assertEqual(loop["assessment"], "insufficient_shared_points")
        self.assertFalse(loop["independently_verified"])

    def test_high_covisibility_does_not_override_a_context_jump(self):
        positions = [[i * .01 + (10 if i >= 50 else 0), 0, 0] for i in range(101)]
        rec, records = fake_model([(positions, range(40)),
                                  ([[.48, .01, 0], [.49, .01, 0], [.5, .01, 0]], range(40))])
        report = audit_model(rec, records, projection=PROJECTION, loop_pairs=[("s0_49.jpg", "s1_1.jpg")])
        loop = next(c for c in report["loop_candidates"] if c["origin"] == "provided_pair")
        self.assertEqual(loop["evidence"]["direct_shared_points"], 40)
        self.assertEqual(loop["assessment"], "context_discontinuity")
        self.assertIn("severe_jump", loop["context_flags"])

    def test_unregistered_source_and_loop_endpoint_are_reported(self):
        rec, records = fake_model([([[0, 0, 0], [.1, 0, 0], [.2, 0, 0]], range(5)),
                                   ([[0, 1, 0], [.1, 1, 0], [.2, 1, 0]], range(5))],
                                  missing={"s1_0.jpg", "s1_1.jpg", "s1_2.jpg"})
        report = audit_model(rec, records, projection=PROJECTION, loop_pairs=[("s0_1.jpg", "s1_1.jpg")])
        self.assertEqual(report["sources"]["video1.mp4"]["registered"], 0)
        self.assertFalse(report["sources"]["video1.mp4"]["quality"]["usable_continuity"])
        self.assertTrue(any(c["assessment"] == "unregistered_pose" for c in report["loop_candidates"]))
        self.assertEqual(report["independent_query_sources"], [])
        self.assertEqual(set(report["roles"].values()), {"mapping"})

    def test_manifest_rejects_duplicate_names_and_source_id_aliasing(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            for rows in ([['same', 0, 0, 'a', 0], ['same', 1, .1, 'a', 0]],
                         [['a0', 0, 0, 'a', 0], ['b0', 0, 0, 'b', 0]]):
                with path.open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['name', 'frame', 'time', 'source', 'source_id'])
                    writer.writerows(rows)
                with self.assertRaises(ValueError):
                    read_manifest(path)


if __name__ == "__main__":
    unittest.main()
