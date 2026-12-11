"""Native, tiny PnP fixture for explicit low-support view re-registration."""
import importlib.util
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pycolmap as pc


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
SCRIPT = ROOT/'experiments/reregister_positioning_20261203.py'
spec = importlib.util.spec_from_file_location('reregistration_experiment',SCRIPT)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
from position_all_videos_20261203 import SOURCE_ORDER


def recovery_scene():
    """Four known views support 48 points; fifth pixels have a deliberately bad pose."""
    rng = np.random.default_rng(20261204)
    xyz = rng.uniform([-.6,-.5,4.],[1.5,.5,7.],size=(48,3))
    rec = pc.Reconstruction()
    rec.add_camera_with_trivial_rig(pc.Camera(camera_id=1,model='SIMPLE_PINHOLE',
                                            width=960,height=540,params=[800,480,270]))
    centers = ([0.,0.,0.],[.5,.1,0.],[1.,-.1,.1],[1.5,.05,0.],[.8,.2,.1])
    angle = .15
    fifth_rotation = np.array([[np.cos(angle),0.,np.sin(angle)],
                               [0.,1.,0.],[-np.sin(angle),0.,np.cos(angle)]])
    truth_pose = None
    for ident,center in enumerate(centers,1):
        center = np.asarray(center)
        rotation = np.eye(3) if ident<5 else fifth_rotation
        true_pose = pc.Rigid3d(pc.Rotation3d(rotation),-rotation@center)
        in_camera = xyz@rotation.T-rotation@center
        pixels = 800*in_camera[:,:2]/in_camera[:,2,None]+[480,270]
        initial_pose = true_pose if ident<5 else pc.Rigid3d(pc.Rotation3d(),[8.,2.,1.])
        rec.add_image_with_trivial_frame(
            pc.Image(image_id=ident,camera_id=1,name=f'view_{ident}.jpg',
                     points2D=[pc.Point2D(xy=xy) for xy in pixels]),initial_pose)
        if ident==5:
            truth_pose = true_pose.matrix().copy()
    rec.add_image_with_trivial_frame(
        pc.Image(image_id=6,camera_id=1,name='no_matches.jpg',points2D=[]))
    for index,point in enumerate(xyz):
        track = pc.Track()
        for ident in range(1,5):
            track.add_element(ident,index)
        rec.add_point3D(point,track)
    records = [{'name':image.name,'source':f'video_{ident}.mp4','source_id':ident,
                'frame':0,'time':0.}
               for ident,image in sorted(rec.images.items())]
    return rec,records,truth_pose


def tiny_cache(rec,path):
    """Database path used by production, with an explicit zero-feature image."""
    database = pc.Database.open(path)
    try:
        for camera in rec.cameras.values():
            database.write_camera(camera,use_camera_id=True)
        for rig in rec.rigs.values():
            database.write_rig(rig,use_rig_id=True)
        for frame in rec.frames.values():
            database.write_frame(frame,use_frame_id=True)
        for ident,image in rec.images.items():
            database.write_image(image,use_image_id=True)
            pixels = np.asarray([point.xy for point in image.points2D],dtype=np.float32).reshape(-1,2)
            database.write_keypoints(ident,pixels)
        indices = np.arange(48,dtype=np.uint32)
        matches = np.column_stack((indices,indices))
        for first in range(1,6):
            for second in range(first+1,6):
                database.write_two_view_geometry(first,second,pc.TwoViewGeometry(
                    config=pc.TwoViewGeometryConfiguration.CALIBRATED,
                    inlier_matches=matches))
        options = pc.DatabaseCacheOptions()
        options.min_num_matches = 15
        options.load_all_images = True
        options.image_names = {image.name for image in rec.images.values()}
        return pc.DatabaseCache.create(database,options)
    finally:
        database.close()


class NativeReregistrationTests(unittest.TestCase):
    def test_real_native_options_serialize_sets_and_enum_names(self):
        native_options = experiment.registration_options({7,1}).todict()
        converted = experiment.json_compatible(native_options)
        result = json.loads(json.dumps(converted,allow_nan=False))
        self.assertEqual(result['constant_cameras'],[1,7])
        self.assertEqual(result['constant_rigs'],[])
        self.assertEqual(result['image_selection_method'],
                         native_options['image_selection_method'].name)
        self.assertIs(result['abs_pose_refine_focal_length'],False)

    def test_serialization_rejects_unknown_objects(self):
        with self.assertRaises(TypeError):
            experiment.json_compatible({'unrecognized':object()})

    def test_selects_low_support_from_any_source_and_missing_manifest_rows(self):
        rec,records,_ = recovery_scene()
        rec.add_image_with_trivial_frame(
            pc.Image(image_id=8,camera_id=1,name='old_source_low.jpg',
                     points2D=[pc.Point2D(xy=point.xy.copy())
                               for point in rec.image(1).points2D[:15]]),
            pc.Rigid3d())
        for index,point in enumerate(rec.image(1).points2D[:15]):
            rec.add_observation(point.point3D_id,pc.TrackElement(8,index))
        self.assertEqual(rec.image(8).num_points3D,15)
        records.extend([
            {'name':'missing_from_model.jpg','source':'other.mp4','source_id':99,'frame':1,'time':.5},
            {'name':'old_source_low.jpg','source':'legacy.mp4','source_id':0,'frame':1,'time':.5}])
        selected = experiment.select_targets(rec,records,support_threshold=30)
        actual = {row['name']:(row['reason'],row['pre_support']) for row in selected}
        self.assertEqual(actual,{
            'view_5.jpg':('low_support',0),
            'no_matches.jpg':('unregistered',None),
            'missing_from_model.jpg':('unregistered',None),
            'old_source_low.jpg':('low_support',15)})
        self.assertEqual(len(selected),4)

    def test_registration_options_keep_calibration_fixed(self):
        options = experiment.registration_options({1,7})
        self.assertEqual(options.constant_cameras,{1,7})
        self.assertFalse(options.abs_pose_refine_focal_length)
        self.assertFalse(options.abs_pose_refine_extra_params)
        self.assertEqual(options.abs_pose_min_num_inliers,30)
        self.assertEqual(options.abs_pose_max_error,4.)
        self.assertEqual(options.abs_pose_min_inlier_ratio,.25)
        self.assertTrue(options.check())

    def test_recovers_bad_pose_without_moving_valid_views_or_landmarks(self):
        rec,records,truth_pose = recovery_scene()
        before_poses = {ident:rec.image(ident).cam_from_world().matrix().copy()
                        for ident in range(1,5)}
        before_k = rec.camera(1).params.copy()
        before_xyz = {ident:point.xyz.copy() for ident,point in rec.points3D.items()}
        before_associations = {ident:[point.point3D_id for point in rec.image(ident).points2D]
                               for ident in range(1,5)}
        self.assertEqual(rec.image(5).num_points3D,0)
        self.assertGreater(np.linalg.norm(rec.image(5).cam_from_world().matrix()-truth_pose),1.)
        with tempfile.TemporaryDirectory() as directory:
            cache = tiny_cache(rec,Path(directory)/'tiny.db')
            targets = experiment.select_targets(rec,records,support_threshold=30)
            reports = experiment.reregister_targets(rec,cache,targets)
        by_name = {row['name']:row for row in reports}
        self.assertEqual(set(by_name),{'view_5.jpg','no_matches.jpg'})
        recovered = by_name['view_5.jpg']
        self.assertTrue(recovered['success'])
        self.assertEqual(recovered['before_support'],0)
        self.assertEqual(recovered['after_support'],48)
        self.assertGreaterEqual(recovered['visible_points3D'],48)
        self.assertTrue(rec.image(5).has_pose)
        self.assertEqual(rec.image(5).num_points3D,48)
        np.testing.assert_allclose(rec.image(5).cam_from_world().matrix(),truth_pose,atol=2e-5,rtol=0.)
        rejected = by_name['no_matches.jpg']
        self.assertFalse(rejected['success'])
        self.assertEqual(rejected['after_support'],0)
        self.assertEqual(rejected['visible_points3D'],0)
        self.assertIn(6,rec.images)
        self.assertEqual(rec.image(6).name,'no_matches.jpg')
        self.assertFalse(rec.image(6).has_pose)
        self.assertEqual(len(rec.image(6).points2D),0)
        self.assertEqual(set(rec.images),{1,2,3,4,5,6})
        self.assertEqual(set(rec.reg_image_ids()),{1,2,3,4,5})
        np.testing.assert_array_equal(rec.camera(1).params,before_k)
        for ident,pose in before_poses.items():
            np.testing.assert_array_equal(rec.image(ident).cam_from_world().matrix(),pose)
            self.assertEqual([point.point3D_id for point in rec.image(ident).points2D],
                             before_associations[ident])
        self.assertEqual(set(rec.points3D),set(before_xyz))
        for ident,xyz in before_xyz.items():
            np.testing.assert_array_equal(rec.point3D(ident).xyz,xyz)
        rec.update_point_3d_errors()
        self.assertTrue(np.isfinite(rec.compute_mean_reprojection_error()))
        self.assertLess(rec.compute_mean_reprojection_error(),1e-4)

    def test_native_recovery_writes_complete_readable_checkpoint_metadata(self):
        rec,records,_ = recovery_scene()
        for source_id,row in enumerate(records):
            row['source'] = SOURCE_ORDER[source_id]
            row['source_id'] = source_id
        manifest_hash = 'a'*64
        input_points = rec.num_points3D()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            cache = tiny_cache(rec,output/'tiny.db')
            targets = experiment.select_targets(rec,records)
            results = experiment.reregister_targets(rec,cache,targets)
            before_poses = {ident:rec.image(ident).cam_from_world().matrix().copy()
                            for ident in rec.reg_image_ids()}
            before_k = rec.camera(1).params.copy()
            with (output/'frames.csv').open('w',encoding='utf-8',newline='') as handle:
                writer = csv.DictWriter(handle,fieldnames=['name','frame','time','source','source_id'])
                writer.writeheader()
                writer.writerows(records)
            with (output/'sources.csv').open('w',encoding='utf-8',newline='') as handle:
                writer = csv.DictWriter(handle,fieldnames=['source_id','source'])
                writer.writeheader()
                writer.writerows({'source_id':row['source_id'],'source':row['source']}
                                 for row in records)
            raw_hashes = {name:hashlib.sha256((output/name).read_bytes()).hexdigest()
                          for name in ('frames.csv','sources.csv')}
            options = experiment.registration_options(rec.cameras)
            experiment.write_provenance(output,{'manifest_hash':manifest_hash,
                                                'pipeline_retriangulation_done':True},options)
            experiment.write_outputs(rec,records,results,targets,output,
                                     manifest_hash,input_points,.125,
                                     held_out_sources=['video7.mp4'],
                                     training_partition={'geometry_origin':'fresh_training_only_global_mapping'})
            # Read every generated JSON file, including the native-options payload
            # that previously failed before a real recovery run could begin.
            metadata = {path.name:json.loads(path.read_text(encoding='utf-8'))
                        for path in output.glob('*.json')}
            self.assertTrue({'provenance.json','frame_status.json','reregistration.json'}<=set(metadata))
            self.assertNotIn('reregistration_failed.json',metadata)
            self.assertFalse((output/'solve.json').exists())
            provenance = metadata['provenance.json']
            self.assertEqual(provenance['native_options']['constant_cameras'],[1])
            self.assertEqual(provenance['native_options']['constant_rigs'],[])
            self.assertEqual(provenance['native_options']['image_selection_method'],
                             options.image_selection_method.name)
            self.assertTrue(provenance['pipeline_retriangulation_done'])
            self.assertFalse(provenance['retriangulation_in_this_stage'])
            report = metadata['reregistration.json']
            self.assertEqual(report['phase'],'reregistration_complete')
            self.assertEqual(report['held_out_sources'],['video7.mp4'])
            self.assertEqual(report['training_partition']['geometry_origin'],'fresh_training_only_global_mapping')
            self.assertEqual(report['manifest_hash'],manifest_hash)
            self.assertEqual(report['registered'],5)
            self.assertEqual(report['landmarks'],48)
            self.assertEqual(report['target_count'],2)
            self.assertEqual(report['native_success_count'],1)
            self.assertEqual(report['unknown_names'],['no_matches.jpg'])
            self.assertFalse(report['runtime_published'])
            self.assertFalse(report['navigation_accepted'])
            self.assertTrue(report['retriangulation_done'])
            self.assertTrue(report['pipeline_retriangulation_done'])
            self.assertFalse(report['retriangulation_in_this_stage'])
            statuses = {row['name']:row for row in metadata['frame_status.json']}
            self.assertEqual(set(statuses),{row['name'] for row in records})
            self.assertFalse(statuses['no_matches.jpg']['registered'])
            self.assertTrue(statuses['no_matches.jpg']['targeted'])
            self.assertEqual(statuses['no_matches.jpg']['support'],0)
            recovered = next(row for row in report['targets'] if row['name']=='view_5.jpg')
            self.assertEqual(recovered['before_support'],0)
            self.assertEqual(recovered['after_support'],48)
            self.assertNotEqual(recovered['before']['pose'],recovered['after']['pose'])
            self.assertEqual(report['frames_sha256'],raw_hashes['frames.csv'])
            self.assertEqual(report['sources_sha256'],raw_hashes['sources.csv'])
            for name,expected in raw_hashes.items():
                self.assertEqual(hashlib.sha256((output/name).read_bytes()).hexdigest(),expected)
            self.assertEqual(report['frame_status_sha256'],
                             hashlib.sha256((output/'frame_status.json').read_bytes()).hexdigest())
            model_path = output/'sparse/0'
            model_hashes = {path.name:hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in model_path.glob('*.bin')}
            self.assertTrue(model_hashes)
            self.assertEqual(report['model_sha256'],model_hashes)
            reloaded = pc.Reconstruction(model_path)
            self.assertEqual(reloaded.num_reg_images(),5)
            self.assertEqual(reloaded.num_points3D(),48)
            self.assertEqual(reloaded.image(5).num_points3D,48)
            np.testing.assert_array_equal(rec.camera(1).params,before_k)
            for ident,pose in before_poses.items():
                np.testing.assert_array_equal(rec.image(ident).cam_from_world().matrix(),pose)
                np.testing.assert_array_equal(reloaded.image(ident).cam_from_world().matrix(),pose)


if __name__=='__main__':
    unittest.main()
