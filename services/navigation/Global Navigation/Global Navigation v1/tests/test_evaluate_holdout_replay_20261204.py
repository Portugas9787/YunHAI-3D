"""Small fixtures only: no video decoding, model loading or replay."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'experiments/evaluate_holdout_replay_20261204.py'


def load_tool():
    assert SCRIPT.is_file(), 'holdout replay evaluator is not implemented'
    spec = importlib.util.spec_from_file_location('holdout_replay_eval', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(frame, time, kind, **extra):
    result = dict(frame=str(frame), time=str(time), valid='1' if kind == 'pose' else '0',
                  status='dropped' if kind == 'drop' else 'measured',
                  processing_ms='' if kind == 'drop' else '2',
                  latency_ms='' if kind == 'drop' else '12')
    if kind == 'pose':
        result.update(cx='1', cy='2', cz='3', fx='0', fy='0', fz='1')
    elif kind == 'heading':
        result.update(heading_only_fx='0', heading_only_fy='0', heading_only_fz='1')
    result.update(extra)
    return result


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.tool = load_tool()

    def test_irregular_pts_tail_and_dropped_frames_are_time_weighted(self):
        rows = [row(0, 0, 'pose'), row(1, .1, 'heading'), row(2, .4, 'drop'), row(3, .7, 'pose')]
        r = self.tool.summarize_rows(rows, duration_s=1., input_frames=4,
                                     tracker_summary=dict(stream_wall_s=2., frames=4, processed=3, valid=2, dropped=1))
        self.assertEqual(r['frame_counts']['position_and_heading'], 2)
        self.assertAlmostEqual(r['coverage_seconds']['position_and_heading'], .2)
        self.assertAlmostEqual(r['coverage_seconds']['heading_only'], .1)
        self.assertAlmostEqual(r['coverage_seconds']['unknown'], .7)
        self.assertAlmostEqual(r['longest_no_position']['duration_s'], .6)
        self.assertAlmostEqual(r['rates_hz']['input_frames_per_source_second'], 4.)
        self.assertAlmostEqual(r['rates_hz']['processed_updates_per_tracker_wall_second'], 1.5)
        self.assertAlmostEqual(r['rates_hz']['position_updates_per_tracker_wall_second'], 1.)
        self.assertEqual(r['latency_ms']['processed']['processing_ms']['count'], 3)
        self.assertEqual(r['latency_ms']['position']['latency_ms']['count'], 2)

    def test_leading_and_trailing_unknown_are_not_discarded(self):
        r = self.tool.summarize_rows([row(0, .2, 'heading'), row(1, .7, 'drop')], duration_s=1., input_frames=2)
        self.assertAlmostEqual(r['coverage_seconds']['unknown'], .9)
        self.assertAlmostEqual(r['longest_no_position']['duration_s'], 1.)
        self.assertIsNone(r['first_position_source_s'])

    def test_incomplete_duplicate_or_invalid_pose_is_rejected(self):
        for rows, count in [([row(0, 0, 'pose')], 2),
                            ([row(0, 0, 'pose'), row(2, .5, 'pose')], 2),
                            ([row(0, 0, 'pose'), row(1, 0, 'pose')], 2),
                            ([row(0, 0, 'pose', cx='nan')], 1),
                            ([row(0, 0, 'heading', heading_only_fz='')], 1)]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.tool.summarize_rows(rows, duration_s=1., input_frames=count)

    def test_sse_coalescing_does_not_change_input_coverage(self):
        rows = [row(0, 0, 'pose'), row(1, .2, 'drop'), row(2, .4, 'heading'), row(3, .6, 'pose')]
        events = [dict(event='start', source='video7.mp4', probe_receipt=dict(elapsed_s=1.)),
                  dict(event='pose', frame=0, time=0., valid=1, probe_receipt=dict(elapsed_s=1.03, source_delay_ms=30.)),
                  dict(event='pose', frame=3, time=.6, valid=1, probe_receipt=dict(elapsed_s=1.65, source_delay_ms=50.)),
                  dict(event='eof', source='video7.mp4', probe_receipt=dict(elapsed_s=2.))]
        report = self.tool.summarize_rows(rows, duration_s=.8, input_frames=4, events=events)
        self.assertEqual(report['http_receipt']['pose_updates'], 2)
        self.assertEqual(report['frame_counts']['total'], 4)
        self.assertEqual(report['http_receipt']['pose_updates_per_wall_second'], 2.)
        self.assertAlmostEqual(report['coverage_seconds']['position_and_heading'], .2)
        events[2]['time'] = .7
        with self.assertRaises(ValueError):
            self.tool.summarize_rows(rows, duration_s=.8, input_frames=4, events=events)

    def test_supplied_empty_or_incomplete_event_log_is_not_a_success(self):
        for events in ([], [dict(event='start', source='video7.mp4')]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                self.tool.summarize_rows([row(0, 0, 'pose')], duration_s=1., input_frames=1, events=events)

    def test_sparse_valid_sample_does_not_cover_a_long_pts_hole(self):
        rows = [row(0, 0, 'pose'), row(1, 2., 'unknown'), row(2, 2.04, 'pose')]
        r = self.tool.summarize_rows(rows, duration_s=2.08, input_frames=3, nominal_fps=25.)
        self.assertAlmostEqual(r['sampling']['support_cap_s'], .06)
        self.assertAlmostEqual(r['sampling']['unobserved_s'], 1.94)
        self.assertAlmostEqual(r['coverage_seconds']['position_and_heading'], .1)
        self.assertAlmostEqual(r['longest_no_position']['start_s'], .06)
        self.assertAlmostEqual(r['longest_no_position']['end_s'], 2.04)

    def test_one_valid_sample_has_bounded_support_without_a_cadence(self):
        r = self.tool.summarize_rows([row(0, 0, 'pose')], duration_s=20., input_frames=1)
        self.assertAlmostEqual(r['coverage_seconds']['position_and_heading'], .1)
        self.assertAlmostEqual(r['sampling']['unobserved_s'], 19.9)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tool = load_tool()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / 'video7.mp4'
        self.video.write_bytes(b'fixture query, never decoded')
        query_sha = hashlib.sha256(self.video.read_bytes()).hexdigest()
        self.map = self.root / 'runtime'
        self.map.mkdir()
        self.sources = {f'train{i}.mp4': hashlib.sha256(str(i).encode()).hexdigest() for i in range(16)}
        training = [dict(file=k, sha256=v) for k, v in self.sources.items()]
        self.inputs = dict(records=[dict(name=f'x{i}.jpg', source=k) for i, k in enumerate(self.sources)],
                           sources=self.sources, training_sources=training, held_out_sources=['video7.mp4'],
                           held_out_sha256={'video7.mp4': query_sha},
                           calibration=dict(model=0, width=960, height=540, params=[856., 480., 270.],
                                            sha256='a'*64, provenance_sha256='b'*64, declared_sources=training[:2]),
                           initialized_from_existing_model=False, inherited_xyz=False, inherited_camera_poses=False)
        self.inputs['manifest_hash'] = self.tool.manifest_identity(self.inputs)
        self.inputs_path = self.root / 'inputs.json'
        self.write(self.inputs_path, self.inputs)
        self.frozen = dict(training_sources=copy.deepcopy(training))
        self.write(self.map / 'frozen.json', self.frozen)
        self.prior = dict(model='SIMPLE_PINHOLE', width=960, height=540, params=[856., 480., 270.])
        self.write(self.map / 'query_camera.json', self.prior)

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_binds_all_three_inputs_and_declares_limitations(self):
        self.write(self.map / 'coordinates.json', dict(basis=[[1, 0, 0], [0, 1, 0]], origin=[0, 0, 0]))
        self.write(self.map / 'route_graph.json', dict(nodes=[], edges=[]))
        result = self.tool.bind_sources(self.map, self.inputs_path, self.video)
        self.assertEqual(result['training_source_count'], 16)
        self.assertFalse(result['query_in_training_hashes'])
        self.assertEqual(result['query_camera']['sha256'], self.tool.digest(self.map / 'query_camera.json'))
        self.assertEqual(result['query_video']['sha256'], self.tool.digest(self.video))
        self.assertEqual(result['runtime_coordinates']['sha256'], self.tool.digest(self.map / 'coordinates.json'))
        self.assertEqual(result['runtime_route_graph']['sha256'], self.tool.digest(self.map / 'route_graph.json'))
        self.assertFalse(result['metric_pose_accuracy_measured'])

    def test_rejects_query_as_training_or_reused_xyz_or_changed_records(self):
        mutations = [lambda x: x['sources'].update({'video7.mp4': x['held_out_sha256']['video7.mp4']}),
                     lambda x: x.update(inherited_xyz=True),
                     lambda x: x['records'][0].update(source='video7.mp4')]
        for mutation in mutations:
            value = copy.deepcopy(self.inputs)
            mutation(value)
            self.write(self.inputs_path, value)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.tool.bind_sources(self.map, self.inputs_path, self.video)

    def test_rejects_wrong_runtime_sources_and_changed_query_intrinsics(self):
        self.frozen['training_sources'][0]['sha256'] = 'f'*64
        self.write(self.map / 'frozen.json', self.frozen)
        with self.assertRaisesRegex(ValueError, 'Runtime frozen sources'):
            self.tool.bind_sources(self.map, self.inputs_path, self.video)
        self.frozen['training_sources'] = self.inputs['training_sources']
        self.write(self.map / 'frozen.json', self.frozen)
        self.prior['params'][0] = 900.
        self.write(self.map / 'query_camera.json', self.prior)
        with self.assertRaisesRegex(ValueError, 'prior differs'):
            self.tool.bind_sources(self.map, self.inputs_path, self.video)

    def test_cli_parses_fixture_without_decoding_or_loading_a_model(self):
        import csv
        csv_path = self.root / 'poses.csv'
        rows = [row(0, 0, 'pose'), row(1, .5, 'drop')]
        with csv_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        self.write(csv_path.with_suffix('.json'), dict(source='video7.mp4', frames=2, processed=1, valid=1,
                                                      dropped=1, stream_wall_s=1.2))
        output = self.root / 'report.json'
        argv = [str(SCRIPT), '--csv', str(csv_path), '--video', str(self.video), '--map', str(self.map),
                '--training-inputs', str(self.inputs_path), '--output', str(output)]
        with patch.object(sys, 'argv', argv), patch.object(self.tool, 'video_metadata',
                return_value=dict(frames=2, duration_s=1., nominal_average_fps=2.)):
            self.tool.main()
        report = json.loads(output.read_text(encoding='utf-8'))
        self.assertEqual(report['artifacts']['csv']['sha256'], self.tool.digest(csv_path))
        self.assertEqual(report['coverage_percent']['unknown'], 90.)
        self.assertFalse(report['metric_pose_accuracy_measured'])

    def test_server_snapshot_binds_the_running_prior_and_map(self):
        self.assertTrue(hasattr(self.tool, 'bind_server_session'), 'server fingerprint binding is not implemented')
        app = SCRIPT.parents[1] / 'app'
        sys.path.insert(0, str(app))
        from phone_pair_tools.map_store import read_map
        from phone_pair_tools.navigation_session import session_key
        for name in ('orb_global.npz', 'refill_bank.npz', 'reference.png', 'coordinates.json',
                     'sparse/0/cameras.bin', 'sparse/0/images.bin', 'sift/index.json', 'sift/sources.json'):
            file = self.map / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b'fixture artifact: no model is loaded')
        snapshot = self.root / 'server-session.json'
        key = session_key(read_map(self.map), app / 'server.py')
        self.write(snapshot, dict(key=key, busy=False))
        self.assertTrue(self.tool.bind_server_session(snapshot, self.map)['verified'])
        self.prior['params'][0] = 900.
        self.write(self.map / 'query_camera.json', self.prior)
        with self.assertRaisesRegex(ValueError, 'Server session'):
            self.tool.bind_server_session(snapshot, self.map)


if __name__ == '__main__':
    unittest.main()
