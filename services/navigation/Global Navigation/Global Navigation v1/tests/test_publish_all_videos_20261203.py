"""Publication gates only; tests never run asset export or reconstruction."""
import json
from contextlib import closing
from pathlib import Path
import sys
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from publish_all_videos_20261203 import (
    EXPECTED_SOURCES, camera_gate, cache_input_hashes, coverage_report, digest, geometry_gate, inventory_gate, model_hashes,
    provenance_gate, reviewed_audit_gate, validate_network,
)


class PublicationGateTests(unittest.TestCase):
    def test_registered_views_need_three_points_but_unknown_samples_are_retained(self):
        source = "route_sample1.mp4"
        records = [("a",0,0.,source,0),("b",1,.2,source,0),
                   ("missing",2,.3,source,0),("c",3,.4,source,0)]
        images = {i:SimpleNamespace(image_id=i,name=name,has_pose=True,num_points3D=i-1,
                                   projection_center=lambda i=i:np.array([i*.1,0.,0.]))
                  for i,name in enumerate(("a","b","c"),1)}
        images[4] = SimpleNamespace(image_id=4,name="missing",has_pose=False,num_points3D=0)
        track = SimpleNamespace(length=lambda:3, elements=[SimpleNamespace(image_id=i) for i in (1,2,3)])
        points = {i:SimpleNamespace(error=.6,track=track) for i in range(18)}
        rec = SimpleNamespace(images=images,points3D=points,is_valid=lambda:True,
                              num_points3D=lambda:18,compute_mean_reprojection_error=lambda:.6)
        with self.assertRaisesRegex(ValueError,r"3 registered views.*fewer than 3.*a:0.*b:1.*c:2"):
            geometry_gate(rec,records,[Path(source)])
        for image in images.values():
            if image.has_pose:
                image.num_points3D = 3
        result = geometry_gate(rec,records,[Path(source)])
        self.assertEqual((result["registered"],result["sampled"]),(3,4))
        self.assertTrue(result["partial_coverage"])
        self.assertEqual(result["source_coverage"][0]["missing_intervals"][0]["first_missing_name"],"missing")

    def test_finite_projection_sentinels_from_failed_free_ba_are_rejected(self):
        # Observed failure: 19 points around 3.35e153..1.34e154 px, despite a
        # finite mean and the solver reporting that its solution was usable.
        bad_points = {1000+i:SimpleNamespace(error=float(error))
                      for i,error in enumerate(np.linspace(3.351951982485649e153,1.3407807929942597e154,19))}
        for reported_mean in (3.309e149, .624):
            with self.subTest(reported_mean=reported_mean):
                rec = SimpleNamespace(images={}, points3D=bad_points, is_valid=lambda:True,
                    num_points3D=lambda:19, compute_mean_reprojection_error=lambda:reported_mean)
                with self.assertRaisesRegex(ValueError, r"19 points.*invalid projection.*1000"):
                    geometry_gate(rec, [], [])

    def test_exact_candidate_manifest_and_review_are_required(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); model = root / "model"; model.mkdir()
            for name in ("cameras.bin", "images.bin", "points3D.bin"):
                (model/name).write_bytes(name.encode())
            manifest = root / "frames.csv"; manifest.write_text("original sampled rows", encoding="utf-8")
            audit = root / "audit.json"
            report = dict(continuity_screen_passed=True, manifest_covers_all_registered=True,
                          inputs=dict(model_file_sha256=model_hashes(model), manifest_sha256=digest(manifest)))
            audit.write_text(json.dumps(report), encoding="utf-8")
            signature = digest(audit)
            reviewed_audit_gate(model, manifest, audit, signature, require_review=True)
            with self.assertRaisesRegex(ValueError, "review"):
                reviewed_audit_gate(model, manifest, audit, None, require_review=True)
            manifest.write_text("removed a missing sample", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest"):
                reviewed_audit_gate(model, manifest, audit, signature, require_review=True)
            manifest.write_text("original sampled rows", encoding="utf-8")
            (model / "images.bin").write_bytes(b"another candidate")
            with self.assertRaisesRegex(ValueError, "model"):
                reviewed_audit_gate(model, manifest, audit, signature, require_review=True)

    def test_a_failed_audit_cannot_be_overridden_by_its_review_hash(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); model = root / "model"; model.mkdir()
            for name in ("cameras.bin", "images.bin", "points3D.bin"):
                (model/name).write_bytes(b"model")
            manifest = root / "frames.csv"; manifest.write_text("samples", encoding="utf-8")
            audit = root / "audit.json"
            audit.write_text(json.dumps(dict(continuity_screen_passed=False, manifest_covers_all_registered=True,
                inputs=dict(model_file_sha256=model_hashes(model),manifest_sha256=digest(manifest)))), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "continuity"):
                reviewed_audit_gate(model, manifest, audit, digest(audit), require_review=True)

    def test_inventory_uses_full_video_hashes_and_all_seventeen_sources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            names = ["route_sample1.mp4"] + sorted(EXPECTED_SOURCES - {"route_sample1.mp4"})
            selected, records = [], []
            for i, name in enumerate(names):
                path = root / name; path.write_bytes(f"video-{i}".encode())
                selected.append(dict(name=name, path=str(path), sha256=digest(path)))
                records.append((f"frame{i}.jpg", 0, 0., name, i))
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps(dict(selected_count=17, selected=selected)), encoding="utf-8")
            sources, hashes = inventory_gate(inventory, records)
            self.assertEqual(len(sources), 17)
            self.assertIn("map_pillar.mp4", [p.name for p in sources])
            self.assertEqual(len(set(hashes)), 17)
            (root / "route_sample2.mp4").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                inventory_gate(inventory, records)

    def test_camera_gate_rejects_multiple_cameras_and_changed_intrinsics(self):
        def camera(params=(856.75, 480., 270.)):
            return SimpleNamespace(model_name="SIMPLE_PINHOLE", width=960, height=540, params=np.array(params))
        rec = SimpleNamespace(cameras={1:camera()}, images={1:SimpleNamespace(has_pose=True,camera_id=1)})
        baseline = SimpleNamespace(cameras={1:camera()})
        camera_gate(rec, baseline)
        rec.cameras[2] = camera()
        with self.assertRaisesRegex(ValueError, "camera"):
            camera_gate(rec, baseline)
        rec.cameras = {1:camera((900.,480.,270.))}
        with self.assertRaisesRegex(ValueError, "baseline"):
            camera_gate(rec, baseline)

    def test_network_cannot_bridge_an_unregistered_sample(self):
        records = [("a",0,0.,"route_sample1.mp4",0), ("missing",1,.1,"route_sample1.mp4",0),
                   ("b",2,.2,"route_sample1.mp4",0)]
        nodes = [dict(id="n0",name="a",sample_index=0,xy=[0.,0.],source="route_sample1.mp4"),
                 dict(id="n2",name="b",sample_index=2,xy=[1.,0.],source="route_sample1.mp4")]
        graph = dict(nodes=nodes, edges=[dict(id="e0",observed_edge_id="e0",kind="observed",source="n0",target="n2",cost=1.,path_relative_xy=[[0.,0.],[1.,0.]])])
        with self.assertRaisesRegex(ValueError, "consecutive"):
            validate_network(graph, records, {"a", "b"})
        graph["edges"] = []
        validate_network(graph, records, {"a", "b"})

    def test_missing_samples_are_reported_without_requiring_full_registration(self):
        records = [(f"f{i}", i, float(i), "route_sample1.mp4", 0) for i in range(6)]
        report = coverage_report(records, {"f0", "f1", "f4", "f5"})[0]
        self.assertEqual((report["sampled"], report["registered"]), (6, 4))
        self.assertEqual(report["missing_intervals"][0]["samples"], 2)
        self.assertEqual(report["unsupported_time_gaps"][0]["duration_s"], 3.)
        self.assertEqual(len(records), 6)

    def test_network_cannot_bridge_a_long_time_gap_between_sampled_frames(self):
        records = [(f"f{i}", i, stamp, "route_sample1.mp4", 0)
                   for i, stamp in enumerate((0., .2, .4, 2.4, 2.6))]
        nodes = [dict(id=f"n{i}", name=r[0], sample_index=i, xy=[float(i), 0.])
                 for i, r in enumerate(records)]
        graph = dict(nodes=nodes, edges=[dict(id="e0", observed_edge_id="e0", kind="observed",
            source="n2", target="n3", cost=1., path_relative_xy=[[2.,0.],[3.,0.]])])
        with self.assertRaisesRegex(ValueError, "time gap"):
            validate_network(graph, records, {r[0] for r in records})

    def test_changed_inventory_cannot_relabel_an_older_model(self):
        from build_all_videos_20261203 import signature
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = [("a", 0, 0., "route_sample1.mp4", 0)]
            identity = dict(records=[dict(name="a",frame=0,time=0.,source="route_sample1.mp4",source_id=0)],
                            sources={"route_sample1.mp4":"old-video-sha"})
            marker = signature(identity)
            (root/"inputs.json").write_text(json.dumps(dict(manifest_hash=marker, **identity)), encoding="utf-8")
            solve = root/"solve.json"; solve.write_text(json.dumps(dict(manifest_hash=marker)), encoding="utf-8")
            provenance_gate(root, solve, records, {"route_sample1.mp4":"old-video-sha"})
            with self.assertRaisesRegex(ValueError, "modeling"):
                provenance_gate(root, solve, records, {"route_sample1.mp4":"new-video-sha"})

    def test_cache_identity_binds_images_and_descriptor_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp); (root/"images").mkdir()
            (root/"images/a.jpg").write_bytes(b"original-jpeg")
            with closing(sqlite3.connect(root/"database.db")) as db, db:
                db.execute("CREATE TABLE cameras(camera_id,model,width,height,params,prior_focal_length)")
                db.execute("INSERT INTO cameras VALUES(1,0,960,540,?,1)",(b"intrinsics",))
                db.execute("CREATE TABLE images(image_id,name,camera_id)")
                db.execute("INSERT INTO images VALUES(1,'a.jpg',1)")
                db.execute("CREATE TABLE keypoints(image_id,rows,cols,data)")
                db.execute("INSERT INTO keypoints VALUES(1,1,2,?)",(b"keypoint",))
                db.execute("CREATE TABLE descriptors(image_id,type,rows,cols,data)")
                db.execute("INSERT INTO descriptors VALUES(1,0,1,1,?)",(b"a",))
            records = [("a.jpg",0,0.,"route_sample1.mp4",0)]
            before = cache_input_hashes(root, records)
            (root/"images/a.jpg").write_bytes(b"replacement-jpeg")
            self.assertNotEqual(cache_input_hashes(root, records), before)
            (root/"images/a.jpg").write_bytes(b"original-jpeg")
            with closing(sqlite3.connect(root/"database.db")) as db, db:
                db.execute("UPDATE descriptors SET data=?",(b"b",))
            self.assertNotEqual(cache_input_hashes(root, records), before)

    def test_network_coordinates_must_match_actual_model_projection(self):
        records = [("a",0,0.,"route_sample1.mp4",0)]
        graph = dict(nodes=[dict(id="n0",name="a",sample_index=0,xy=[0.,0.])], edges=[])
        image = SimpleNamespace(name="a",has_pose=True,projection_center=lambda:np.array([2.,3.,4.]))
        rec = SimpleNamespace(images={1:image})
        coordinates = dict(basis=[[1.,0.,0.],[0.,1.,0.]],origin=[1.,1.,0.])
        with self.assertRaisesRegex(ValueError,"projection"):
            validate_network(graph, records, {"a"}, reconstruction=rec, coordinates=coordinates)
        graph["nodes"][0]["xy"] = [1.,2.]
        validate_network(graph, records, {"a"}, reconstruction=rec, coordinates=coordinates)


if __name__ == "__main__":
    unittest.main()
