"""Small synthetic fixtures: never runs a video, tracker, or model."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from experiments.evaluate_holdout_replay_20261204 import summarize_rows


def load_tool():
    path = Path(__file__).resolve().parents[1] / 'experiments/visualize_holdout_replay_20261204.py'
    assert path.is_file(), 'Replay visualization is not implemented'
    spec = importlib.util.spec_from_file_location('replay_visual', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    rows = []
    for i, (time, kind) in enumerate([(0., 'pose'), (.04, 'pose'), (.08, 'heading'), (.12, 'drop'), (.16, 'pose'), (.8, 'pose')]):
        row = dict(frame=str(i), time=str(time), valid='1' if kind == 'pose' else '0',
                   status='dropped' if kind == 'drop' else 'measured')
        if kind == 'pose':
            row.update(cx=str(i+10), cy='20', cz='30', fx='1', fy='0', fz='0')
        if kind == 'heading':
            row.update(heading_only_fx='1', heading_only_fy='0', heading_only_fz='0')
        rows.append(row)
    events = [dict(event='start', source='video7.mp4')]
    for row in (rows[0], rows[-1]):
        events.append(dict(event='pose', **row))
    events.append(dict(event='eof', source='video7.mp4'))
    report = summarize_rows(rows, duration_s=.84, input_frames=6, events=events, nominal_fps=25.)
    report['video_metadata'] = dict(frames=6, duration_s=.84, nominal_average_fps=25.)
    coordinates = dict(basis=[[1, 0, 0], [0, 1, 0]], origin=[10, 20, 30])
    graph = dict(nodes=[dict(id='a', xy=[0, 0]), dict(id='b', xy=[5, 0])],
                 edges=[dict(source='a', target='b', kind='observed', path_relative_xy=[[0, 0], [5, 0]])])
    return report, rows, events, coordinates, graph


class ReplayVisualizationTests(unittest.TestCase):
    def test_no_unknown_or_sparse_gap_connection_and_exact_projection(self):
        tool = load_tool()
        data = tool.derive_plot_data(*fixture())
        self.assertEqual([p['frame'] for p in data['positions']], [0, 1, 4, 5])
        self.assertEqual(data['positions'][0]['xy'], [0., 0.])
        self.assertEqual(data['positions'][-1]['xy'], [5., 0.])
        self.assertEqual(data['position_segments'], [[0, 1]])
        self.assertTrue(any(a <= .22 and b >= .8 and kind == 'unknown' for a, b, kind in data['intervals']))
        self.assertAlmostEqual(sum(b-a for a,b,k in data['intervals']), .84)

    def test_report_or_delivered_pose_disagreement_is_rejected(self):
        tool = load_tool()
        report, rows, events, coords, graph = fixture()
        bad = copy.deepcopy(report)
        bad['coverage_seconds']['position_and_heading'] += .1
        with self.assertRaises(ValueError):
            tool.derive_plot_data(bad, rows, events, coords, graph)
        events[1]['cx'] = '999'
        with self.assertRaises(ValueError):
            tool.derive_plot_data(report, rows, events, coords, graph)

    def test_synthetic_render_creates_three_pngs_without_model(self):
        from PIL import Image
        tool = load_tool()
        data = tool.derive_plot_data(*fixture())
        with tempfile.TemporaryDirectory() as tmp:
            paths = tool.render_plots(data, Path(tmp), caption='SYNTHETIC FIXTURE - not a replay result')
            self.assertEqual(len(paths), 3)
            for path in paths:
                with Image.open(path) as image:
                    image.verify()

    def test_artifact_runtime_and_session_bindings_reject_mixed_inputs(self):
        tool = load_tool()
        report, rows, events, coords, graph = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); runtime = root/'map'; runtime.mkdir()
            csv_path, events_path, evaluation = root/'results.csv', root/'events.jsonl', root/'evaluation.json'
            fields = sorted({k for r in rows for k in r})
            with csv_path.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
            events_path.write_text('\n'.join(json.dumps(e) for e in events), encoding='utf-8')
            def write(path, value):
                path.write_text(json.dumps(value), encoding='utf-8')
            write(runtime/'frozen.json', {'fixture':True})
            write(runtime/'query_camera.json', {'fixture':True})
            write(runtime/'coordinates.json', coords)
            graph.update(map_coordinates_sha256=tool.evaluator.digest(runtime/'coordinates.json'),
                         map_frozen_sha256=tool.evaluator.digest(runtime/'frozen.json'))
            write(runtime/'route_graph.json', graph)
            report['artifacts'] = {'csv':tool.evaluator.artifact(csv_path), 'events':tool.evaluator.artifact(events_path),
                                   'evaluator':tool.evaluator.artifact(Path(tool.evaluator.__file__))}
            report['provenance'] = {'runtime_frozen':tool.evaluator.artifact(runtime/'frozen.json'),
                                    'query_camera':tool.evaluator.artifact(runtime/'query_camera.json'),
                                    'runtime_coordinates':tool.evaluator.artifact(runtime/'coordinates.json'),
                                    'runtime_route_graph':tool.evaluator.artifact(runtime/'route_graph.json'),
                                    'server_session':{'verified':True}}
            write(evaluation, report)
            self.assertEqual(len(tool.load_bound_inputs(evaluation,csv_path,events_path,runtime)['positions']),4)
            report['provenance']['server_session']['verified'] = False; write(evaluation, report)
            with self.assertRaisesRegex(ValueError, 'server'):
                tool.load_bound_inputs(evaluation,csv_path,events_path,runtime)
            report['provenance']['server_session']['verified'] = True; write(evaluation, report)
            write(runtime/'coordinates.json', dict(coords, origin=[99,20,30]))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                tool.load_bound_inputs(evaluation,csv_path,events_path,runtime)
            write(runtime/'coordinates.json', coords)
            graph['edges'][0]['path_relative_xy'] = [[100,0],[200,0]]
            write(runtime/'route_graph.json', graph)
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                tool.load_bound_inputs(evaluation,csv_path,events_path,runtime)
            graph['edges'][0]['path_relative_xy'] = [[0,0],[5,0]]
            write(runtime/'route_graph.json', graph)
            csv_path.write_text(csv_path.read_text()+'\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                tool.load_bound_inputs(evaluation,csv_path,events_path,runtime)


if __name__ == '__main__':
    unittest.main()
