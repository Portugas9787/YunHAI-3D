"""Actual native camera regrouping and focal-only/joint BA on a tiny scene."""
import importlib.util
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pycolmap as pc

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
SCRIPT=ROOT/'experiments/refine_group_intrinsics_20261204.py'
spec=importlib.util.spec_from_file_location('group_intrinsics_experiment',SCRIPT)
experiment=importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def scene(*, rotation_epsilon=None):
    rec=pc.Reconstruction()
    rec.add_camera_with_trivial_rig(pc.Camera(camera_id=1,model='SIMPLE_PINHOLE',
        width=960,height=540,params=[856.7547169811321,480,270]))
    rng=np.random.default_rng(41)
    xyz=rng.uniform([-.6,-.5,4.],[1.4,.5,7.],size=(48,3))
    records=[]
    for ident in range(1,7):
        source='source_a.mp4' if ident<=3 else 'source_b.mp4'
        focal=780. if ident<=3 else 910.
        center=np.array([.25*(ident-1),.08*(ident%2),.03*ident])
        rotation=pc.Rotation3d() if rotation_epsilon is None else pc.Rotation3d(
            np.array([.1*ident,-.03*ident,.02*ident]))
        camera_xyz=(rotation.matrix()@(xyz-center).T).T
        pixels=focal*camera_xyz[:,:2]/camera_xyz[:,2,None]+[480,270]
        translation=-rotation.matrix()@center
        if rotation_epsilon is not None:
            rotation=pc.Rotation3d(rotation.quat.copy()*(1+rotation_epsilon))
        rec.add_image_with_trivial_frame(pc.Image(image_id=ident,camera_id=1,
            name=f'{ident}.jpg',points2D=[pc.Point2D(xy=x) for x in pixels]),
            pc.Rigid3d(rotation,translation))
        records.append(dict(name=f'{ident}.jpg',source=source,frame=ident,time=ident*.5,source_id=int(ident>3)))
    rec.add_image_with_trivial_frame(pc.Image(image_id=7,camera_id=1,name='unknown.jpg'))
    records.append(dict(name='unknown.jpg',source='source_b.mp4',frame=7,time=3.5,source_id=1))
    records.append(dict(name='missing.jpg',source='source_a.mp4',frame=8,time=4.,source_id=0))
    for index,point in enumerate(xyz):
        track=pc.Track()
        for ident in range(1,7):track.add_element(ident,index)
        rec.add_point3D(point,track)
    return rec,records


class GroupIntrinsicsTests(unittest.TestCase):
    def test_actual_focal_solve_only_normalizes_nontrivial_rotation(self):
        for epsilon in (0.,1e-15):
            with self.subTest(epsilon=epsilon):
                rec,records=scene(rotation_epsilon=epsilon)
                experiment.split_cameras_by_source(rec,records)
                ids,xyz=experiment.point_state(rec)
                report=experiment.solve_grouped_model(rec,records,phase='focal-only',
                    seconds=5,iterations=40,threads=1)
                self.assertTrue(report['is_solution_usable'])
                self.assertLess(report['final_mean_reprojection_px'],1e-5)
                diag=report['fixed_state_diagnostics']
                self.assertGreater(diag['constructor_pose']['rotation_matrix_max_abs_change'],0)
                self.assertLess(diag['constructor_pose']['rotation_matrix_max_abs_change'],1e-14)
                self.assertEqual(diag['constructor_pose']['translation_max_abs_change'],0)
                self.assertEqual(diag['solver_pose']['rotation_matrix_max_abs_change'],0)
                self.assertEqual(diag['solver_pose']['translation_max_abs_change'],0)
                self.assertEqual(diag['point_xyz_max_abs_change'],0)
                after_ids,after_xyz=experiment.point_state(rec)
                np.testing.assert_array_equal(ids,after_ids)
                np.testing.assert_array_equal(xyz,after_xyz)

    def test_larger_constructor_rotation_change_and_any_translation_change_rejected(self):
        rec,records=scene(rotation_epsilon=1e-12)
        experiment.split_cameras_by_source(rec,records)
        with self.assertRaisesRegex(ValueError,'Fixed camera pose changed'):
            experiment.solve_grouped_model(rec,records,phase='focal-only',seconds=5,
                iterations=2,threads=1)
        rec,_=scene(rotation_epsilon=0.)
        before=experiment.image_state(rec)
        frame=rec.frame(rec.image(1).frame_id)
        pose=frame.rig_from_world
        frame.rig_from_world=pc.Rigid3d(pose.rotation,pose.translation+[1e-15,0,0])
        with self.assertRaisesRegex(ValueError,'Fixed camera pose changed'):
            experiment.check_image_state(rec,before,fixed_poses=True)

    def test_fixed_point_coordinate_change_still_rejected_after_native_solve(self):
        rec,records=scene(rotation_epsilon=0.)
        experiment.split_cameras_by_source(rec,records)
        real_constructor=pc.create_default_bundle_adjuster
        class ChangedPointAfterNativeSolve:
            def __init__(self,*args):self.native=real_constructor(*args)
            def solve(self):
                summary=self.native.solve()
                point=next(iter(rec.points3D.values()))
                point.xyz=point.xyz+[1e-12,0,0]
                return summary
        with patch.object(pc,'create_default_bundle_adjuster',ChangedPointAfterNativeSolve):
            with self.assertRaisesRegex(ValueError,'fixed 3D coordinates: max_abs='):
                experiment.solve_grouped_model(rec,records,phase='focal-only',seconds=5,
                    iterations=40,threads=1)

    def test_manifest_derived_holdout_counts_and_missing_marker_rejection(self):
        sources=[s for s in experiment.SOURCE_ORDER if s!='video7.mp4']
        rows=[];declared=[]
        for sid,source in enumerate(sources):
            count=306 if sid<4 else 305
            declared.append(dict(file=source,sampled=count))
            rows.extend(dict(name=f'{sid}_{i}.jpg',source=source) for i in range(count))
        self.assertEqual(len(rows),4884)
        metadata=dict(training_sources=declared,held_out_sources=['video7.mp4'])
        counts=experiment.validate_source_manifest(rows,metadata)
        self.assertEqual(sum(counts.values()),4884)
        self.assertNotIn('video7.mp4',counts)
        with self.assertRaisesRegex(ValueError,'held-out'):
            experiment.validate_source_manifest(rows,dict(training_sources=declared))
        with self.assertRaisesRegex(ValueError,'counts'):
            experiment.validate_source_manifest(rows[:-1],metadata)
        info=experiment.dataset_metadata(rows)
        self.assertEqual(info['held_out_sources'],['video7.mp4'])
        self.assertFalse(info['query_source_filtered_from_model'])
        self.assertFalse(info['external_focal_estimate_imported'])

    def test_split_preserves_geometry_ids_and_all_associations(self):
        rec,records=scene()
        poses={i:im.cam_from_world().matrix().copy() for i,im in rec.images.items() if im.has_pose}
        points={i:p.xyz.copy() for i,p in rec.points3D.items()}
        associations={i:[p.point3D_id for p in im.points2D] for i,im in rec.images.items()}
        frames={i:im.frame_id for i,im in rec.images.items()}
        groups=experiment.split_cameras_by_source(rec,records)
        self.assertEqual(groups,{'source_a.mp4':1,'source_b.mp4':2})
        self.assertTrue(rec.is_valid())
        self.assertEqual(rec.num_cameras(),2)
        self.assertEqual(rec.num_rigs(),2)
        self.assertEqual({i:im.frame_id for i,im in rec.images.items()},frames)
        self.assertFalse(rec.image(7).has_pose)
        self.assertEqual(len(records),8)
        for i,pose in poses.items():np.testing.assert_array_equal(rec.image(i).cam_from_world().matrix(),pose)
        for i,xyz in points.items():np.testing.assert_array_equal(rec.point3D(i).xyz,xyz)
        for i,ids in associations.items():self.assertEqual([p.point3D_id for p in rec.image(i).points2D],ids)
        for i,im in rec.images.items():
            self.assertEqual(im.camera_id,1 if i<=3 else 2)
            self.assertEqual(rec.frame(im.frame_id).image_ids[0].sensor_id.id,im.camera_id)
            np.testing.assert_array_equal(im.camera.params,[856.7547169811321,480,270])

    def test_options_are_focal_only_or_explicit_joint_pcg(self):
        focal=experiment.group_options(phase='focal-only',seconds=20,iterations=30,threads=2)
        self.assertTrue(focal.refine_focal_length)
        self.assertFalse(focal.refine_principal_point)
        self.assertFalse(focal.refine_extra_params)
        self.assertFalse(focal.refine_rig_from_world)
        self.assertFalse(focal.refine_points3D)
        self.assertFalse(focal.ceres.auto_select_solver_type)
        joint=experiment.group_options(phase='joint',seconds=20,iterations=30,threads=2)
        self.assertTrue(joint.refine_points3D)
        self.assertTrue(joint.refine_rig_from_world)
        self.assertEqual(joint.ceres.solver_options.linear_solver_type.name,'ITERATIVE_SCHUR')
        self.assertEqual(joint.ceres.solver_options.preconditioner_type.name,'SCHUR_JACOBI')
        self.assertFalse(joint.ceres.solver_options.use_explicit_schur_complement)

    def test_actual_focal_only_and_joint_solve_keep_unknown_and_observations(self):
        rec,records=scene()
        experiment.split_cameras_by_source(rec,records)
        before_poses={i:im.cam_from_world().matrix().copy() for i,im in rec.images.items() if im.has_pose}
        before_points={i:p.xyz.copy() for i,p in rec.points3D.items()}
        associations={i:[p.point3D_id for p in im.points2D] for i,im in rec.images.items()}
        rec.update_point_3d_errors();before=rec.compute_mean_reprojection_error()
        report=experiment.solve_grouped_model(rec,records,phase='focal-only',seconds=20,iterations=40,threads=2)
        self.assertTrue(report['is_solution_usable'])
        self.assertLess(rec.compute_mean_reprojection_error(),before*.01)
        self.assertAlmostEqual(rec.camera(1).params[0],780.,places=4)
        self.assertAlmostEqual(rec.camera(2).params[0],910.,places=4)
        for i,pose in before_poses.items():np.testing.assert_array_equal(rec.image(i).cam_from_world().matrix(),pose)
        for i,xyz in before_points.items():np.testing.assert_array_equal(rec.point3D(i).xyz,xyz)
        for i in (1,2):np.testing.assert_array_equal(rec.camera(i).params[1:],[480,270])
        # A small actual joint PCG run exercises regrouped rigs and free focal.
        for ident in (3,4,5,6):
            frame=rec.frame(rec.image(ident).frame_id)
            pose=frame.rig_from_world
            frame.rig_from_world=pc.Rigid3d(pose.rotation,pose.translation+[.002,-.001,.001])
        for point in rec.points3D.values():point.xyz=point.xyz+[.001,.0005,-.001]
        rec.update_point_3d_errors();before_joint=rec.compute_mean_reprojection_error()
        joint=experiment.solve_grouped_model(rec,records,phase='joint',seconds=20,iterations=40,threads=2)
        self.assertTrue(joint['is_solution_usable'])
        self.assertLess(rec.compute_mean_reprojection_error(),before_joint)
        self.assertTrue(rec.is_valid())
        self.assertFalse(rec.image(7).has_pose)
        self.assertEqual(len(records),8)
        self.assertEqual(rec.num_points3D(),48)
        for i,ids in associations.items():self.assertEqual([p.point3D_id for p in rec.image(i).points2D],ids)
        for i in (1,2):
            np.testing.assert_array_equal(rec.camera(i).params[1:],[480,270])
            self.assertTrue(np.isfinite(rec.camera(i).params).all())

    def test_actual_output_report_model_hashes_and_unknown_rows(self):
        rec,records=scene()
        sources=experiment.SOURCE_ORDER[:2]
        for row in records:
            row['source']=sources[0] if row['source']=='source_a.mp4' else sources[1]
        groups=experiment.split_cameras_by_source(rec,records)
        solver=experiment.solve_grouped_model(rec,records,phase='focal-only',seconds=20,iterations=40,threads=2)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('frames.csv','sources.csv'):
                with (root/name).open('w',encoding='utf-8',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(records[0]))
                    writer.writeheader();writer.writerows(records)
            partition=dict(geometry_origin='fresh_training_only_global_mapping',held_out_sources=['video7.mp4'])
            report=experiment.write_outputs(rec,records,root,groups,
                dict(manifest_hash='small-fixture',pipeline_retriangulation_done=True,
                     training_partition=partition,initialized_from_existing_model=False,
                     initialization_provenance={'fixture':'fresh GP'}),solver,phase='focal-only',
                source_candidate=root/'input',input_file_sha256={str(root/'input/positioning.json'):'a'*64})
            actual=json.loads((root/'group_intrinsics.json').read_text(encoding='utf-8'))
            self.assertEqual(actual['phase'],'group_focal_only_complete')
            self.assertTrue(actual['numerically_valid'])
            self.assertEqual(set(actual['unknown_names']),{'unknown.jpg','missing.jpg'})
            self.assertEqual(actual['sampled_rows'],8)
            self.assertTrue(actual['original_observations_preserved'])
            self.assertTrue(actual['pipeline_retriangulation_done'])
            self.assertFalse(actual['retriangulation_in_this_stage'])
            self.assertFalse(actual['runtime_published'])
            self.assertEqual(actual['training_partition'],partition)
            self.assertIs(actual['initialized_from_existing_model'],False)
            self.assertEqual(actual['source_candidate'],str(root/'input'))
            self.assertEqual(actual['input_file_sha256'],{str(root/'input/positioning.json'):'a'*64})
            self.assertEqual(actual['initialization_provenance'],{'fixture':'fresh GP'})
            self.assertFalse((root/'solve.json').exists())
            statuses=json.loads((root/'frame_status.json').read_text(encoding='utf-8'))
            self.assertEqual(len(statuses),8)
            self.assertEqual(sum(r['registered'] for r in statuses),6)
            for key,name in [('frames_sha256','frames.csv'),('sources_sha256','sources.csv'),('frame_status_sha256','frame_status.json')]:
                self.assertEqual(actual[key],experiment.digest(root/name))
            for name,sha in actual['model_sha256'].items():
                self.assertEqual(sha,experiment.digest(root/'sparse/0'/name))
            loaded=pc.Reconstruction(root/'sparse/0')
            self.assertTrue(loaded.is_valid())
            self.assertEqual(loaded.num_cameras(),2)
            self.assertEqual(loaded.num_points3D(),48)
            self.assertEqual(actual['solver']['native_options_text'],solver['native_options_text'])
            self.assertEqual(actual['solver']['fixed_state_diagnostics'],solver['fixed_state_diagnostics'])


if __name__=='__main__':unittest.main()
