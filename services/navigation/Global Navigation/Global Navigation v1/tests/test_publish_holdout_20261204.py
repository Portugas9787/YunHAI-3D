"""Tiny provenance/calibration fixtures; never load or publish a real candidate."""
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import patch

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import publish_holdout_20261204 as pub


def camera(ident, focal=800.):
    return pc.Camera(camera_id=ident, model="SIMPLE_PINHOLE", width=960, height=540,
                     params=[focal,480.,270.])


def fixture_sources(root):
    names = ["route_sample1.mp4"] + sorted(pub.TRAINING_SOURCES - {"route_sample1.mp4"})
    selected, records = [], []
    for i,name in enumerate(names + ["video7.mp4"]):
        path = root / name
        path.write_bytes(f"original-video-{i}".encode())
        selected.append(dict(name=name,path=str(path),sha256=pub.digest(path)))
        if i < 16:
            records.append((f"r{i}.jpg",0,0.,name,i))
    inputs = dict(records=[dict(zip(("name","frame","time","source","source_id"),r)) for r in records],
                  sources={s["name"]:s["sha256"] for s in selected[:-1]},
                  held_out_sources=["video7.mp4"], held_out_sha256={"video7.mp4":selected[-1]["sha256"]})
    inventory = root / "inventory.json"
    pub.save_json(inventory,dict(selected_count=17,selected=selected))
    return records,inputs,inventory


class HoldoutPublicationTests(unittest.TestCase):
    def test_assets_releases_check_model_before_builders_and_after_validation(self):
        from test_group_intrinsics_stage import scene
        from builder import assets as asset_builder,route_network
        from phone_pair_tools import map_store
        from tracker import navigation_assets
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);stage=root/'stage';(stage/'sparse/0').mkdir(parents=True)
            rec,rows=scene();rec.write(stage/'sparse/0')
            expected_registered={im.name for im in rec.images.values() if im.has_pose}
            del rec
            original_model_hashes=pub.model_hashes(stage/'sparse/0')
            records=[tuple(r[k] for k in ('name','frame','time','source','source_id')) for r in rows]
            prior=dict(model='SIMPLE_PINHOLE',width=960,height=540,params=[800,480,270])
            frozen=dict(fixture=True)
            pub.save_json(stage/'frozen.json',frozen)
            pub.save_json(stage/'query_camera.json',prior)
            frozen_sha=pub.digest(stage/'frozen.json')
            pub.save_json(stage/'frozen_publication.json',dict(frozen_sha256=frozen_sha))
            publication=dict(partial_coverage=True,query_camera=prior,
                query_camera_sha256=pub.digest(stage/'query_camera.json'),completed_solver={'solver_converged':False},
                publication_input_sha256='unchanged-id',
                **{k:[] for k in pub.ROUTE_METADATA_KEYS})
            publication['route_sources']=['route_sample1.mp4']
            refs=[];events=[];native_rec=pc.Reconstruction
            def load(path):
                obj=native_rec(path);refs.append(weakref.ref(obj));events.append('load');return obj
            def no_live(stage_name):
                self.assertTrue(all(ref() is None for ref in refs),stage_name)
                events.append(stage_name)
            def build(stage,ready):
                no_live('build_assets');ready.mkdir()
                for name in ('frozen.json','query_camera.json'):
                    (ready/name).write_bytes((stage/name).read_bytes())
                pub.save_json(ready/'coordinates.json',dict(basis=[[1,0,0],[0,1,0]],origin=[0,0,0]))
            def network(stage,ready):
                no_live('build_network')
                return (dict(map_coordinates_sha256=pub.digest(ready/'coordinates.json'),
                    geometry_status='passed',primary_source='route_sample1.mp4',component_count=1),
                    dict(reachable=True,reason='ok',cost=1.25))
            def validate(graph,manifest,registered,*,reconstruction,coordinates,route_sources):
                self.assertEqual(registered,expected_registered)
                self.assertEqual(reconstruction.num_points3D(),48)
                self.assertEqual(manifest,records);events.append('validate')
                return dict(fixture_validation=True)
            output=root/'exported'
            with patch.object(pc,'Reconstruction',load),patch.object(pub,'verify_stage',lambda *a:None),\
                 patch.object(pub,'verify_frozen',lambda *a:None),patch.object(pub,'read_manifest',lambda *a:records),\
                 patch.object(pub,'geometry_gate',lambda *a:None),patch.object(asset_builder,'build_assets',build),\
                 patch.object(route_network,'build_network',network),patch.object(pub,'validate_route_network',validate),\
                 patch.object(navigation_assets,'resolve_query_camera',lambda *a,**k:camera(1,800.)),\
                 patch.object(map_store,'read_map',lambda *a:no_live('read_map')):
                pub.assets(stage,output,publication,[])
            self.assertEqual(events,['load','build_assets','build_network','load','validate','read_map'])
            self.assertEqual(pub.model_hashes(stage/'sparse/0'),original_model_hashes)
            self.assertEqual(pub.digest(output/'frozen.json'),frozen_sha)
            result=pub.read_json(output/'publication_result.json')
            self.assertEqual(result,pub.read_json(stage/'publication_result.json'))
            self.assertEqual(result['publication_input_sha256'],'unchanged-id')
            self.assertFalse(result['completed_solver']['solver_converged'])
            self.assertEqual(result['initial_plan_cost'],1.25)
            self.assertFalse(result['default_pointer_changed'])

    def test_explicit_road_role_metadata_defaults_to_five_new_routes_and_changes_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            records,inputs,_=fixture_sources(Path(tmp))
            registered={r[0] for r in records}
            info=pub.route_metadata(records,registered)
            self.assertEqual(info['route_sources'],[f'route_sample{i}.mp4' for i in range(1,6)])
            self.assertEqual(len(info['localization_sources']),16)
            self.assertEqual(len(info['localization_only_sources']),11)
            self.assertEqual(info['source_role_counts']['localization']['registered'],16)
            only_primary=pub.route_metadata(records,registered,['route_sample1.mp4'])
            self.assertNotEqual(pub.signature(info),pub.signature(only_primary))
            self.assertEqual(info['localization_sources'],only_primary['localization_sources'])
            for bad in ([],['video7.mp4'],['route_sample2.mp4'],['route_sample1.mp4']*2):
                with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,'route_sources'):
                    pub.route_metadata(records,registered,bad)

    def test_preparation_clones_raw_indices_and_binds_query_and_source_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); raw=root/"raw"; (raw/"images").mkdir(parents=True)
            model=root/"candidate/sparse/0";model.mkdir(parents=True)
            for name in ("cameras.bin","images.bin","points3D.bin"):(model/name).write_bytes(name.encode())
            records=[("a.jpg",0,0.,"walk",0)]
            with (raw/"frames.csv").open("w",newline="") as out:
                writer=csv.writer(out);writer.writerow(("name","frame","time","source","source_id"));writer.writerows(records)
            for name in pub.ORIGIN_FILES:(raw/name).write_bytes(b"original provenance")
            (raw/"images/a.jpg").write_bytes(b"original JPEG bytes")
            with closing(sqlite3.connect(raw/"database.db")) as db,db:
                db.executescript("CREATE TABLE cameras(camera_id,model,width,height,params,prior_focal_length);"
                    "CREATE TABLE images(image_id,name,camera_id);CREATE TABLE keypoints(image_id,rows,cols,data);"
                    "CREATE TABLE descriptors(image_id,type,rows,cols,data);")
                db.execute("INSERT INTO cameras VALUES(1,0,960,540,?,1)",(np.array([800,480,270],np.float64).tobytes(),))
                db.execute("INSERT INTO images VALUES(7,'a.jpg',1)")
                db.execute("INSERT INTO keypoints VALUES(7,1,2,?)",(np.array([[1,2]],np.float32).tobytes(),))
                db.execute("INSERT INTO descriptors VALUES(7,0,1,128,?)",(bytes(range(128)),))
            prior=dict(model="SIMPLE_PINHOLE",width=960,height=540,params=[800,480,270])
            publication=dict(model_file_sha256=pub.model_hashes(model),manifest_sha256=pub.digest(raw/"frames.csv"),
                raw_database_sha256=pub.digest(raw/"database.db"),cache_input_hashes=pub.cache_input_hashes(raw,records),
                origin_file_sha256={n:pub.digest(raw/n) for n in pub.ORIGIN_FILES},query_camera=prior,
                query_camera_sha256=hashlib.sha256(pub.json_bytes(prior)).hexdigest(),
                publication_input_sha256="checked-identity",independent_audit={})
            stage=root/"publication"
            pub.prepare(model,raw,stage,publication)
            self.assertEqual((stage/"database.db").read_bytes(),(raw/"database.db").read_bytes())
            self.assertEqual((stage/"query_camera.json").read_bytes(),pub.json_bytes(prior))
            pub.prepare(model,raw,stage,publication)  # Resume verifies instead of overwriting.
            (stage/"query_camera.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"query prior"):
                pub.verify_stage(stage,publication)
            (stage/"query_camera.json").write_bytes(pub.json_bytes(prior))
            with closing(sqlite3.connect(stage/"database.db")) as db,db:
                db.execute("UPDATE descriptors SET data=?",(bytes(reversed(range(128))),))
            with self.assertRaisesRegex(ValueError,"feature|database"):
                pub.verify_stage(stage,publication)
            self.assertEqual(pub.digest(raw/"database.db"),publication["raw_database_sha256"])

    def test_sources_are_named_bound_to_inputs_and_heldout_is_never_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            records,inputs,inventory=fixture_sources(root)
            sources,hashes=pub.source_gate(inventory,inputs,records)
            self.assertEqual(len(sources),16)
            self.assertNotIn("video7.mp4",[s.name for s in sources])
            self.assertEqual(dict(zip([s.name for s in sources],hashes)),inputs["sources"])
            inputs["sources"]["route_sample2.mp4"]="0"*64
            with self.assertRaisesRegex(ValueError,"SHA|hash|inventory"):
                pub.source_gate(inventory,inputs,records)
            records[0]=(*records[0][:3],"video7.mp4",0)
            with self.assertRaisesRegex(ValueError,"sixteen|training|held.out"):
                pub.source_gate(inventory,inputs,records)

    def test_reference_cameras_are_per_source_without_relabeling_raw_database(self):
        records=[("a",0,0.,"walk_a",0),("b",0,0.,"walk_b",1)]
        images={1:SimpleNamespace(name="a",camera_id=1),2:SimpleNamespace(name="b",camera_id=2)}
        rec=SimpleNamespace(cameras={1:camera(1,500),2:camera(2,1100)},images=images)
        result=pub.reference_camera_gate(rec,records)
        self.assertFalse(result["shared_intrinsics"])
        self.assertEqual(result["reference_camera_by_source"],{"walk_a":1,"walk_b":2})
        images[2].camera_id=1
        with self.assertRaisesRegex(ValueError,"source|group"):
            pub.reference_camera_gate(rec,records)

    def test_raw_camera_prior_and_model_camera_groups_can_differ_but_indices_cannot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/"images").mkdir()
            records=[("a.jpg",0,0.,"walk_a",0),("b.jpg",0,0.,"walk_b",1)]
            prior=dict(camera_id=1,model=0,width=960,height=540,params=[800,480,270])
            with closing(sqlite3.connect(root/"database.db")) as db,db:
                db.executescript("CREATE TABLE cameras(camera_id,model,width,height,params);"
                    "CREATE TABLE images(image_id,name,camera_id);CREATE TABLE keypoints(image_id,rows,cols,data);"
                    "CREATE TABLE descriptors(image_id,rows,cols,data);")
                db.execute("INSERT INTO cameras VALUES(1,0,960,540,?)",(np.array(prior["params"],np.float64).tobytes(),))
                for i,row in enumerate(records,1):
                    (root/"images"/row[0]).write_bytes(b"jpeg")
                    db.execute("INSERT INTO images VALUES(?,?,1)",(i,row[0]))
                    db.execute("INSERT INTO keypoints VALUES(?,1,2,?)",(i,np.array([[i,2]],np.float32).tobytes()))
                    db.execute("INSERT INTO descriptors VALUES(?,1,128,?)",(i,bytes(128)))
            images={i:SimpleNamespace(name=r[0],image_id=i,camera_id=i,has_pose=True,
                                      points2D=[SimpleNamespace(xy=np.array([i,2]))]) for i,r in enumerate(records,1)}
            rec=SimpleNamespace(images=images)
            result=pub.database_gate(root,rec,records,prior)
            self.assertEqual(result["raw_camera_id"],1)
            self.assertTrue(result["reference_camera_ids_may_differ"])
            images[2].image_id=99
            with self.assertRaisesRegex(ValueError,"image|ID|index"):
                pub.database_gate(root,rec,records,prior)

    def test_query_prior_rechecks_pre_holdout_artifact_and_never_uses_model_focal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            records,inputs,_=fixture_sources(root)
            model=root/"old/sparse/0";model.mkdir(parents=True)
            path=model/"cameras.bin"
            path.write_bytes(struct.pack("<QIiQQddd",1,1,0,960,540,800.,480.,270.))
            pub.save_json(root/"old/frozen.json",{"training_sources":[
                {"file":"route_sample1.mp4","sha256":inputs["sources"]["route_sample1.mp4"]}]})
            from prepare_holdout_20261204 import camera_prior
            inputs["calibration"]=camera_prior(path,inputs["sources"],inputs["held_out_sha256"]["video7.mp4"])
            result=pub.query_prior(inputs)
            self.assertEqual(result["params"],[800.,480.,270.])
            self.assertFalse(result["provenance"]["physical_calibration_verified"])
            path.write_bytes(struct.pack("<QIiQQddd",1,1,0,960,540,900.,480.,270.))
            with self.assertRaisesRegex(ValueError,"calibration|artifact|prior"):
                pub.query_prior(inputs)

    def test_completion_binds_model_and_reports_no_convergence_honestly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); model=root/"sparse/0";model.mkdir(parents=True)
            for name in ("cameras.bin","images.bin","points3D.bin"):(model/name).write_bytes(name.encode())
            for name in ("frames.csv","sources.csv"):(root/name).write_bytes(b"all sampled rows")
            report=dict(manifest_hash="identity",phase="group_joint_complete",numerically_valid=True,
                        held_out_sources=["video7.mp4"],model_sha256=pub.model_hashes(model),
                        frames_sha256=pub.digest(root/"frames.csv"),sources_sha256=pub.digest(root/"sources.csv"),
                        solver=dict(is_solution_usable=True,termination_type="TerminationType.NO_CONVERGENCE"))
            path=root/"group_intrinsics.json";pub.save_json(path,report)
            result=pub.completion_gate(path,model,root,"identity")
            self.assertFalse(result["solver_converged"])
            (model/"images.bin").write_bytes(b"different model")
            with self.assertRaisesRegex(ValueError,"model"):
                pub.completion_gate(path,model,root,"identity")

    def test_lineage_reaches_fresh_gp_and_rejects_a_subset_claim_without_origin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/"raw";raw.mkdir()
            for name in ("inputs.json","frames.csv","sources.csv","matching.complete","database.db"):
                (raw/name).write_bytes(name.encode())
            def candidate(name,phase):
                folder=root/name;(folder/"sparse/0").mkdir(parents=True)
                for n in ("cameras.bin","images.bin","points3D.bin"):(folder/"sparse/0"/n).write_bytes((name+n).encode())
                for n in ("frames.csv","sources.csv"):(folder/n).write_bytes((raw/n).read_bytes())
                return folder,dict(phase=phase,manifest_hash="partition",numerically_valid=True,
                    held_out_sources=["video7.mp4"],model_sha256=pub.model_hashes(folder/"sparse/0"),
                    frames_sha256=pub.digest(raw/"frames.csv"),sources_sha256=pub.digest(raw/"sources.csv"))
            gp,first=candidate("fresh-gp","positioning_complete")
            first.update(initialized_from_existing_model=False,
                training_partition=dict(manifest_hash="partition",held_out_sources=["video7.mp4"],
                    training_sources=sorted(pub.TRAINING_SOURCES),geometry_origin="fresh_training_only_global_mapping"),
                source_file_sha256={str(p):pub.digest(p) for p in raw.iterdir()})
            pub.save_json(gp/"positioning.json",first)
            grouped,last=candidate("grouped","group_joint_complete")
            watched=[gp/"positioning.json",gp/"frames.csv",gp/"sources.csv",*(gp/"sparse/0").glob("*.bin")]
            last.update(source_candidate=str(gp),input_file_sha256={str(p):pub.digest(p) for p in watched})
            pub.save_json(grouped/"group_intrinsics.json",last)
            result=pub.lineage_gate(grouped/"group_intrinsics.json",raw,"partition")
            self.assertTrue(result["fresh_training_origin_verified"])
            self.assertEqual(result["phases"],["group_joint_complete","positioning_complete"])
            last.pop("input_file_sha256")
            pub.save_json(grouped/"group_intrinsics.json",last)
            with self.assertRaisesRegex(ValueError,"lineage hashes"):
                pub.lineage_gate(grouped/"group_intrinsics.json",raw,"partition")
            first["initialized_from_existing_model"]=True
            pub.save_json(gp/"positioning.json",first)
            with self.assertRaisesRegex(ValueError,"fresh"):
                pub.lineage_gate(gp/"positioning.json",raw,"partition")

    def test_reregistration_binds_both_triangulation_and_its_original_joint_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=root/"raw";raw.mkdir()
            for name in ("inputs.json","frames.csv","sources.csv","matching.complete","database.db"):
                (raw/name).write_bytes(name.encode())
            def make(name,phase,marker,**extra):
                folder=root/name;(folder/"sparse/0").mkdir(parents=True)
                for n in ("cameras.bin","images.bin","points3D.bin"):(folder/"sparse/0"/n).write_bytes((name+n).encode())
                for n in ("frames.csv","sources.csv"):(folder/n).write_bytes((raw/n).read_bytes())
                report=dict(phase=phase,manifest_hash="partition",numerically_valid=True,
                    held_out_sources=["video7.mp4"],model_sha256=pub.model_hashes(folder/"sparse/0"),
                    frames_sha256=pub.digest(raw/"frames.csv"),sources_sha256=pub.digest(raw/"sources.csv"),**extra)
                pub.save_json(folder/marker,report)
                files=[folder/marker,folder/"frames.csv",folder/"sources.csv",*(folder/"sparse/0").glob("*.bin")]
                return folder,{str(p):pub.digest(p) for p in files}
            gp,gp_hashes=make("gp","positioning_complete","positioning.json",
                initialized_from_existing_model=False,
                training_partition=dict(manifest_hash="partition",held_out_sources=["video7.mp4"],
                    training_sources=sorted(pub.TRAINING_SOURCES),geometry_origin="fresh_training_only_global_mapping"),
                source_file_sha256={str(p):pub.digest(p) for p in raw.iterdir()})
            joint,joint_hashes=make("joint","joint_complete","refinement.json",
                                    source_candidate=str(gp),input_file_sha256=gp_hashes)
            tri,tri_hashes=make("tri","retriangulation_complete","retriangulation.json")
            pub.save_json(tri/"provenance.json",dict(manifest_hash="partition",source_file_sha256=joint_hashes))
            prepared=dict(manifest_hash="partition",candidate=str(joint),
                          input_completion_sha256=pub.digest(joint/"refinement.json"))
            pub.save_json(tri/"prepared.json",prepared)
            rereg,_=make("rereg","reregistration_complete","reregistration.json")
            merged={**tri_hashes,**joint_hashes}
            pub.save_json(rereg/"prepared.json",dict(manifest_hash="partition",input_file_sha256=merged))
            result=pub.lineage_gate(rereg/"reregistration.json",raw,"partition")
            self.assertEqual(result["phases"],["reregistration_complete","retriangulation_complete","joint_complete","positioning_complete"])
            self.assertIn(str((joint/"refinement.json").resolve()),result["file_sha256"])
            pub.save_json(tri/"prepared.json",dict(prepared,input_completion_sha256="0"*64))
            with self.assertRaisesRegex(ValueError,"selection|original joint"):
                pub.lineage_gate(rereg/"reregistration.json",raw,"partition")
            pub.save_json(tri/"prepared.json",prepared)
            other,other_hashes=make("other-joint","joint_complete","refinement.json",
                                    source_candidate=str(gp),input_file_sha256=gp_hashes)
            pub.save_json(tri/"provenance.json",dict(manifest_hash="partition",source_file_sha256=other_hashes))
            with self.assertRaisesRegex(ValueError,"selection"):
                pub.lineage_gate(rereg/"reregistration.json",raw,"partition")
            pub.save_json(tri/"provenance.json",dict(manifest_hash="partition",source_file_sha256=joint_hashes))
            pub.save_json(rereg/"prepared.json",dict(manifest_hash="partition",input_file_sha256={**tri_hashes,**other_hashes}))
            with self.assertRaisesRegex(ValueError,"selection|original joint"):
                pub.lineage_gate(rereg/"reregistration.json",raw,"partition")

    def test_freeze_metadata_does_not_advertise_first_reference_k_as_query_or_universal(self):
        metadata=dict(camera_model="SIMPLE_PINHOLE",intrinsics=[500,480,270],training_sources=[{"file":"a"},{"file":"b"}])
        refs=dict(shared_intrinsics=False,reference_cameras=[dict(camera_id=1,params=[500,480,270]),dict(camera_id=2,params=[1100,480,270])],
                  reference_camera_by_source={"a":1,"b":2})
        prior=dict(model="SIMPLE_PINHOLE",width=960,height=540,params=[800,480,270])
        pub.calibration_metadata(metadata,refs,prior,"query-sha")
        self.assertNotIn("intrinsics",metadata)
        self.assertNotIn("camera_model",metadata)
        self.assertEqual(metadata["query_camera"]["params"],[800,480,270])
        self.assertEqual(metadata["training_sources"][1]["reference_camera_id"],2)

    def test_frozen_resume_seal_rejects_training_or_solver_relabeling(self):
        with tempfile.TemporaryDirectory() as tmp:
            stage=Path(tmp)
            reference=dict(reference_cameras=[{"camera_id":1}],reference_camera_by_source={"train":1})
            publication=dict(publication_input_sha256="reviewed-id",query_camera_sha256="query-sha",
                             reference_calibration=reference,route_sources=['train'],localization_sources=['train'])
            info=dict(publication_input_sha256="reviewed-id",query_camera_sha256="query-sha",**reference,
                      held_out_sources=["video7.mp4"],video7_is_training=False,
                      training_sources=[{"file":"train"}],completed_solver={"solver_converged":False},
                      route_sources=['train'],localization_sources=['train'])
            pub.save_json(stage/"frozen.json",info)
            pub.seal_frozen(stage,publication)
            pub.verify_frozen(stage,publication)
            original=(stage/"frozen.json").read_bytes()
            for changed in (dict(info,training_sources=[{"file":"video7.mp4"}]),
                            dict(info,route_sources=['video7.mp4']),
                            dict(info,completed_solver={"solver_converged":True})):
                pub.save_json(stage/"frozen.json",changed)
                with self.assertRaisesRegex(ValueError,"seal|metadata bytes"):
                    pub.verify_frozen(stage,publication)
                with self.assertRaisesRegex(FileExistsError,"never re-sign"):
                    pub.seal_frozen(stage,publication)
                (stage/"frozen.json").write_bytes(original)
            pub.verify_frozen(stage,publication)

    def test_original_numerical_geometry_guard_is_not_relaxed(self):
        rec=SimpleNamespace(images={},points3D={3:SimpleNamespace(error=1e154)},
                            is_valid=lambda:True,num_points3D=lambda:19,compute_mean_reprojection_error=lambda:1e149)
        with self.assertRaisesRegex(ValueError,"invalid projection"):
            pub.geometry_gate(rec,[],[])


if __name__=="__main__":unittest.main()
