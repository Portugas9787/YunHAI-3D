"""Tiny fixtures check provenance/phase gates without running reconstruction."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pycolmap as pc


SCRIPT = Path(__file__).resolve().parents[1]/'experiments/position_all_videos_20261203.py'
spec = importlib.util.spec_from_file_location('position_experiment', SCRIPT)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)

PCG_SCRIPT = SCRIPT.with_name('refine_positioning_20261203.py')
pcg_spec = importlib.util.spec_from_file_location('pcg_experiment', PCG_SCRIPT)
pcg = importlib.util.module_from_spec(pcg_spec)
pcg_spec.loader.exec_module(pcg)


class SnapshotGuards(unittest.TestCase):
    def fixture(self, root):
        stage, prior = root/'stage', root/'prior'
        stage.mkdir(); prior.mkdir()
        (stage/'inputs.json').write_text(json.dumps({'manifest_hash':'fixture'}))
        for name in ('frames.csv','sources.csv','matching.complete','database.db'):
            (stage/name).write_bytes(name.encode())
        (prior/'database.db').write_bytes(b'standalone snapshot')
        report = dict(manifest_hash='fixture',
                      source_file_sha256={f'/mnt/c/old/{p.name}':experiment.digest(p) for p in stage.iterdir()},
                      snapshot_database_sha256_before_solve=experiment.digest(prior/'database.db'))
        (prior/'provenance.json').write_text(json.dumps(report))
        return stage, prior

    def test_cross_platform_provenance_accepts_unchanged_files(self):
        with tempfile.TemporaryDirectory() as folder:
            stage, prior = self.fixture(Path(folder))
            report = experiment.verify_reusable_snapshot(prior, stage)
            self.assertEqual(report['manifest_hash'], 'fixture')

    def test_modified_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            stage, prior = self.fixture(Path(folder))
            (prior/'database.db').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'snapshot hash'):
                experiment.verify_reusable_snapshot(prior, stage)

    def test_modified_raw_stage_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            stage, prior = self.fixture(Path(folder))
            (stage/'frames.csv').write_text('removed sample')
            with self.assertRaisesRegex(ValueError, 'source artifact'):
                experiment.verify_reusable_snapshot(prior, stage)

    def test_active_wal_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            stage, prior = self.fixture(Path(folder))
            (prior/'database.db-wal').write_bytes(b'pending pages')
            with self.assertRaisesRegex(ValueError, 'SQLite sidecar'):
                experiment.verify_reusable_snapshot(prior, stage)

    def test_gp_options_disable_ba_and_retriangulation(self):
        opts = experiment.positioning_options(['one.jpg'])
        self.assertTrue(opts.mapper.skip_bundle_adjustment)
        self.assertTrue(opts.mapper.skip_retriangulation)
        self.assertFalse(opts.mapper.skip_global_positioning)
        self.assertFalse(opts.mapper.global_positioning.use_gpu)


class PCGStageGuards(unittest.TestCase):
    def partition_fixture(self, held_out):
        sources=[s for s in experiment.SOURCE_ORDER if s not in held_out]
        total=4884 if held_out else 5197
        rows=[dict(name=f'partition_{i}.jpg',source=sources[i%len(sources)],
                   source_id=i%len(sources),frame=i,time=i*.2) for i in range(total)]
        from collections import Counter
        report=dict(held_out_sources=held_out,training_sources=[dict(file=s,sampled=n)
                    for s,n in Counter(r['source'] for r in rows).items()])
        return rows,report

    def test_holdout_partition_accepts_all_16_sources_but_no_query(self):
        rows,report=self.partition_fixture(['video7.mp4'])
        pcg.validate_recording_partition(rows,report)
        report['held_out_sources']=[]
        with self.assertRaises(ValueError):
            pcg.validate_recording_partition(rows,report)

    def test_holdout_partition_rejects_query_source_and_missing_rows(self):
        rows,report=self.partition_fixture(['video7.mp4'])
        with self.assertRaises(ValueError):
            pcg.validate_recording_partition(rows[:-1],report)
        rows[0]['source']='video7.mp4'
        with self.assertRaises(ValueError):
            pcg.validate_recording_partition(rows,report)

    def test_summary_does_not_invent_an_absent_training_source(self):
        rec=pc.Reconstruction()
        report=experiment.summarize_model(rec,[dict(name='one.jpg',frame=0,time=0.,source='route_sample1.mp4',source_id=0)])
        self.assertEqual([s['file'] for s in report['training_sources']],['route_sample1.mp4'])

    def test_pcg_uses_implicit_schur_and_fixed_calibration(self):
        opts = pcg.pcg_options(phase='joint', seconds=10, iterations=2, threads=2)
        self.assertFalse(opts.ceres.auto_select_solver_type)
        self.assertEqual(opts.ceres.solver_options.linear_solver_type.name, 'ITERATIVE_SCHUR')
        self.assertEqual(opts.ceres.solver_options.preconditioner_type.name, 'SCHUR_JACOBI')
        self.assertFalse(opts.ceres.solver_options.use_explicit_schur_complement)
        self.assertFalse(opts.refine_focal_length)
        self.assertFalse(opts.refine_principal_point)
        self.assertFalse(opts.refine_extra_params)
        self.assertFalse(opts.constant_rig_from_world_rotation)
        fixed = pcg.pcg_options(phase='fixed-rotation', seconds=10, iterations=2, threads=2)
        self.assertTrue(fixed.constant_rig_from_world_rotation)

    def test_unfinished_model_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'completion marker'):
                pcg.load_checkpoint(Path(folder))

    def test_invalid_solver_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            pcg.pcg_options(phase='joint',seconds=-1,iterations=2,threads=2)

    def test_support_report_reads_image_point_count_property(self):
        rec = pc.Reconstruction()
        rec.add_camera_with_trivial_rig(pc.Camera(camera_id=1,model='SIMPLE_PINHOLE',
                                                width=100,height=100,params=[100,50,50]))
        rec.add_image_with_trivial_frame(
            pc.Image(image_id=1,camera_id=1,name='unsupported.jpg'),pc.Rigid3d())
        # Unlike Reconstruction.num_points3D(), Image.num_points3D is an int.
        self.assertIsInstance(rec.image(1).num_points3D,int)
        self.assertEqual(pcg.under_supported_views(rec),['unsupported.jpg'])

    def test_native_geometry_filters_bad_points_but_keep_camera_poses(self):
        rec = pc.Reconstruction()
        rec.add_camera_with_trivial_rig(pc.Camera(camera_id=1,model='SIMPLE_PINHOLE',
                                                width=100,height=100,params=[100,50,50]))
        for ident,baseline in enumerate((0.,.5,1.),1):
            features = [pc.Point2D(xy=[50-20*baseline,50]),
                        pc.Point2D(xy=[50+20*baseline,50]),pc.Point2D(xy=[200,200])]
            rec.add_image_with_trivial_frame(
                pc.Image(image_id=ident,camera_id=1,name=f'{ident}.jpg',points2D=features),
                pc.Rigid3d(pc.Rotation3d(),[-baseline,0,0]))
        ids = []
        for index,point in enumerate(([0,0,5],[0,0,-5],[0,0,6])):
            track = pc.Track()
            for ident in (1,2,3):
                track.add_element(ident,index)
            ids.append(rec.add_point3D(np.array(point,dtype=float),track))
        before = set(rec.reg_image_ids())
        counts = pcg.filter_geometry(rec,.01)
        self.assertGreater(counts['negative_depth'],0)
        self.assertGreater(counts['large_normalized_reprojection'],0)
        self.assertEqual(rec.num_points3D(),1)
        self.assertIn(ids[0],rec.point3D_ids())
        self.assertEqual(set(rec.reg_image_ids()),before)

    def test_actual_pcg_fixed_rotation_then_joint_on_nonplanar_scene(self):
        """Exercise real Ceres PCG with 4 cameras / 40 noncoplanar landmarks."""
        rng = np.random.default_rng(71)
        points = rng.uniform([-1.,-.8,4.],[2.5,.8,8.],size=(40,3))
        rec = pc.Reconstruction()
        rec.add_camera_with_trivial_rig(pc.Camera(camera_id=1,model='SIMPLE_PINHOLE',
                                                width=960,height=540,params=[800,480,270]))
        for ident,baseline in enumerate((0.,.7,1.4,2.1),1):
            true_center = np.array([baseline,0.,0.])
            camera_points = points-true_center
            uv = 800*camera_points[:,:2]/camera_points[:,2,None]+[480,270]
            # The last two cameras start with genuinely wrong rotations. The
            # first stage must keep those rotations even if rotating would
            # reduce its residuals. Joint BA is then allowed to refine them.
            angle = (0.,0.,.018,-.014)[ident-1]
            c,s = np.cos(angle),np.sin(angle)
            rotation = np.array([[c,0,s],[0,1,0],[-s,0,c]])
            initial_center = true_center + (np.zeros(3) if ident<3 else rng.normal(0,.04,3))
            rec.add_image_with_trivial_frame(
                pc.Image(image_id=ident,camera_id=1,name=f'pcg_{ident}.jpg',
                         points2D=[pc.Point2D(xy=xy) for xy in uv]),
                pc.Rigid3d(pc.Rotation3d(rotation),-rotation@initial_center))
        for index,point in enumerate(points):
            track = pc.Track()
            for ident in (1,2,3,4):
                track.add_element(ident,index)
            rec.add_point3D(point+rng.normal(0,.05,3),track)
        fixed_k = rec.camera(1).params.copy()
        rotations = {ident:rec.image(ident).cam_from_world().rotation.matrix().copy()
                     for ident in rec.reg_image_ids()}
        rec.update_point_3d_errors()
        initial_error = rec.compute_mean_reprojection_error()
        errors = [initial_error]
        for phase in ('fixed-rotation','joint'):
            opts = pcg.pcg_options(phase=phase,seconds=5,iterations=30,threads=1)
            opts.ceres.solver_options.minimizer_progress_to_stdout = False
            config = pc.BundleAdjustmentConfig()
            for ident in rec.reg_image_ids():
                config.add_image(ident)
            config.fix_gauge(pc.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
            adjuster = pc.create_default_bundle_adjuster(opts,config,rec)
            result = adjuster.solve()
            self.assertTrue(result.is_solution_usable(),result.brief_report())
            del adjuster
            rec.update_point_3d_errors()
            error = rec.compute_mean_reprojection_error()
            self.assertTrue(np.isfinite(error))
            self.assertLess(error,errors[-1])
            errors.append(error)
            np.testing.assert_array_equal(rec.camera(1).params,fixed_k)
            self.assertTrue(all(np.isfinite(im.cam_from_world().matrix()).all()
                                for im in rec.images.values()))
            self.assertTrue(all(np.isfinite(point.xyz).all() for point in rec.points3D.values()))
            if phase=='fixed-rotation':
                for ident,rotation in rotations.items():
                    np.testing.assert_allclose(rec.image(ident).cam_from_world().rotation.matrix(),
                                               rotation,rtol=0,atol=1e-12)
        self.assertLess(errors[-1],initial_error*.1)


if __name__ == '__main__':
    unittest.main()
