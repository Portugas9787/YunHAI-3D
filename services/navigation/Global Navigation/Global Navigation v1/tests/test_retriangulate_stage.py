"""Exercise native triangulation on four cameras, never the real mapping data."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pycolmap as pc


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiments'))
SCRIPT = ROOT/'experiments/retriangulate_positioning_20261203.py'
spec = importlib.util.spec_from_file_location('retriangulation_experiment', SCRIPT)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
from refine_positioning_20261203 import filter_geometry


def partial_scene():
    """Six initial landmarks; fourth view has zero initial 3D associations."""
    rng = np.random.default_rng(20261203)
    points = rng.uniform([-.5,-.4,4.],[1.5,.4,7.],size=(30,3))
    rec = pc.Reconstruction()
    rec.add_camera_with_trivial_rig(pc.Camera(camera_id=1,model='SIMPLE_PINHOLE',
                                            width=960,height=540,params=[800,480,270]))
    graph = pc.CorrespondenceGraph()
    centers = ([0.,0.,0.],[.5,.1,0.],[1.,-.1,0.],[1.5,.05,0.])
    for ident,center in enumerate(centers,1):
        center = np.asarray(center)
        in_camera = points-center
        pixels = 800*in_camera[:,:2]/in_camera[:,2,None]+[480,270]
        rec.add_image_with_trivial_frame(
            pc.Image(image_id=ident,camera_id=1,name=f'tri_{ident}.jpg',
                     points2D=[pc.Point2D(xy=xy) for xy in pixels]),
            pc.Rigid3d(pc.Rotation3d(),-center))
        graph.add_image(ident,len(points))
    indices = np.arange(len(points),dtype=np.uint32)
    matches = np.column_stack((indices,indices))
    for first in range(1,5):
        for second in range(first+1,5):
            graph.add_two_view_geometry(first,second,pc.TwoViewGeometry(
                config=pc.TwoViewGeometryConfiguration.CALIBRATED,
                inlier_matches=matches))
    graph.finalize()
    for index,point in enumerate(points[:6]):
        track = pc.Track()
        for ident in (1,2,3):
            track.add_element(ident,index)
        rec.add_point3D(point,track)
    return rec,graph,points


class NativeRetriangulationTests(unittest.TestCase):
    def test_options_preserve_bounded_native_search(self):
        options = experiment.triangulation_options()
        self.assertEqual(options.max_transitivity,1)
        self.assertEqual(options.complete_max_transitivity,5)
        self.assertEqual(options.min_angle,1.)
        self.assertTrue(options.ignore_two_view_tracks)
        self.assertEqual(options.re_max_trials,1)
        self.assertTrue(options.check())

    def test_adds_structure_and_view_support_without_moving_cameras(self):
        rec,graph,truth = partial_scene()
        self.assertEqual(rec.num_points3D(),6)
        self.assertEqual(rec.image(4).num_points3D,0)
        before_poses = {ident:rec.image(ident).cam_from_world().matrix().copy()
                        for ident in rec.reg_image_ids()}
        before_k = rec.camera(1).params.copy()
        before_names = {ident:im.name for ident,im in rec.images.items()}
        result = experiment.augment_geometry(rec,graph,experiment.triangulation_options())
        self.assertIsInstance(result,dict)
        self.assertGreater(rec.num_points3D(),6)
        self.assertEqual(rec.num_points3D(),len(truth))
        self.assertEqual(rec.image(4).num_points3D,len(truth))
        # Native filters must preserve valid reconstructed support as well.
        filter_geometry(rec,.01)
        rec.update_point_3d_errors()
        self.assertEqual(rec.num_points3D(),len(truth))
        self.assertEqual(rec.image(4).num_points3D,len(truth))
        self.assertEqual({ident:im.name for ident,im in rec.images.items()},before_names)
        self.assertEqual(set(rec.reg_image_ids()),set(before_poses))
        np.testing.assert_array_equal(rec.camera(1).params,before_k)
        for ident,pose in before_poses.items():
            np.testing.assert_array_equal(rec.image(ident).cam_from_world().matrix(),pose)
        self.assertTrue(all(np.isfinite(point.xyz).all() for point in rec.points3D.values()))
        self.assertTrue(np.isfinite(rec.compute_mean_reprojection_error()))
        self.assertLess(rec.compute_mean_reprojection_error(),1e-7)
        recovered = np.stack([point.xyz for point in rec.points3D.values()])
        nearest_truth_errors = np.linalg.norm(recovered[:,None,:]-truth[None,:,:],axis=2).min(axis=1)
        self.assertLess(float(nearest_truth_errors.max()),1e-8)

    def test_sqlite_cache_load_preserves_model_and_adds_unregistered_image(self):
        rec,_,truth = partial_scene()
        database_records,_,_ = partial_scene()
        database_records.add_image_with_trivial_frame(
            pc.Image(image_id=5,camera_id=1,name='unregistered.jpg',points2D=[]))
        before_poses = {ident:rec.image(ident).cam_from_world().matrix().copy()
                        for ident in rec.reg_image_ids()}
        before_k = rec.camera(1).params.copy()
        before_associations = {ident:[point.point3D_id for point in im.points2D]
                               for ident,im in rec.images.items()}
        before_points = {ident:(point.xyz.copy(),
                               [(element.image_id,element.point2D_idx)
                                for element in point.track.elements])
                         for ident,point in rec.points3D.items()}
        indices = np.arange(len(truth),dtype=np.uint32)
        matches = np.column_stack((indices,indices))
        with tempfile.TemporaryDirectory() as folder:
            database = pc.Database.open(Path(folder)/'tiny.db')
            try:
                for camera in database_records.cameras.values():
                    database.write_camera(camera,use_camera_id=True)
                for rig in database_records.rigs.values():
                    database.write_rig(rig,use_rig_id=True)
                for frame in database_records.frames.values():
                    database.write_frame(frame,use_frame_id=True)
                for ident,image in database_records.images.items():
                    database.write_image(image,use_image_id=True)
                    keypoints = np.asarray([point.xy for point in image.points2D],dtype=np.float32).reshape(-1,2)
                    database.write_keypoints(ident,keypoints)
                for first in range(1,5):
                    for second in range(first+1,5):
                        database.write_two_view_geometry(first,second,pc.TwoViewGeometry(
                            config=pc.TwoViewGeometryConfiguration.CALIBRATED,
                            inlier_matches=matches))
                options = pc.DatabaseCacheOptions()
                options.min_num_matches = 15
                options.load_all_images = True
                options.image_names = {im.name for im in database_records.images.values()}
                cache = pc.DatabaseCache.create(database,options)
            finally:
                database.close()
            self.assertEqual(cache.num_images(),5)
            rec.load(cache)
            self.assertEqual(rec.num_points3D(),6)
            self.assertIn(5,rec.images)
            self.assertFalse(rec.image(5).has_pose)
            self.assertEqual(rec.image(5).name,'unregistered.jpg')
            self.assertEqual(len(rec.image(5).points2D),0)
            self.assertEqual(set(rec.points3D),set(before_points))
            for ident,(xyz,track) in before_points.items():
                point = rec.point3D(ident)
                np.testing.assert_array_equal(point.xyz,xyz)
                self.assertEqual([(element.image_id,element.point2D_idx)
                                  for element in point.track.elements],track)
            np.testing.assert_array_equal(rec.camera(1).params,before_k)
            for ident,pose in before_poses.items():
                np.testing.assert_array_equal(rec.image(ident).cam_from_world().matrix(),pose)
            for ident,associations in before_associations.items():
                self.assertEqual([point.point3D_id for point in rec.image(ident).points2D],associations)
            result = experiment.augment_geometry(rec,cache.correspondence_graph,
                                                  experiment.triangulation_options())
            self.assertIsInstance(result,dict)
            filter_geometry(rec,.01)
            rec.update_point_3d_errors()
            self.assertEqual(rec.num_points3D(),len(truth))
            self.assertEqual(rec.image(4).num_points3D,len(truth))
            self.assertFalse(rec.image(5).has_pose)
            self.assertEqual(set(rec.reg_image_ids()),set(before_poses))
            np.testing.assert_array_equal(rec.camera(1).params,before_k)
            for ident,pose in before_poses.items():
                np.testing.assert_array_equal(rec.image(ident).cam_from_world().matrix(),pose)
            self.assertLess(rec.compute_mean_reprojection_error(),1e-7)


if __name__=='__main__':
    unittest.main()
