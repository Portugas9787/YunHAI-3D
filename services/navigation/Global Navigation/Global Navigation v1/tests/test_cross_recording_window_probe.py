"""Small geometric fixtures; no real map, video, or reconstruction is loaded."""
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
import probe_cross_recording_window_20261204 as probe


def image(points):
    data = np.zeros(len(points), dtype=[('xy', '<f8', (2,)), ('point', '<i8')])
    data['point'] = points
    return dict(data=data)


class CrossRecordingRules(unittest.TestCase):
    def setUp(self):
        self.meta = {
            'q': dict(source='query.mp4', time=1.),
            'same': dict(source='query.mp4', time=2.),
            'a': dict(source='other_a.mp4', time=1.),
            'b': dict(source='other_b.mp4', time=1.),
            'c': dict(source='other_a.mp4', time=2.),
            'unknown': dict(source='other_b.mp4', time=3.),
        }

    def test_reference_selection_excludes_same_recording_and_unregistered(self):
        candidates = [(500, 'same', 2), (400, 'unknown', 2),
                      (100, 'a', 2), (90, 'c', 2), (50, 'b', 2)]
        selected = probe.choose_references('q', candidates, self.meta, {'same', 'a', 'b', 'c'}, maximum=2)
        self.assertEqual(selected, ['a', 'b'])

    def test_conflicting_point_ids_rejected_even_with_two_majority_votes(self):
        images = {'q': image([-1, -1, -1, 99, -1, -1]),
                  'same': image([50, 50]), 'a': image([10, 20, 30, 99]),
                  'b': image([10, 21, 30, 99, 40]), 'c': image([20])}
        pairs = {
            'same': (np.array([[5, 0], [5, 1]], np.uint32), 2),
            'a': (np.array([[0, 0], [1, 1], [2, 2], [3, 3]], np.uint32), 2),
            'b': (np.array([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]], np.uint32), 2),
            'c': (np.array([[1, 0]], np.uint32), 2),
        }
        points = {p: dict(xyz=np.array([0., 0., 5.]), error=.2, track_size=3)
                  for p in (10, 20, 21, 30, 40, 50, 99)}
        chosen, stats = probe.cross_correspondences('q', list(pairs), pairs, images, points, self.meta)
        self.assertEqual({r['query_index']: r['point3D_id'] for r in chosen}, {0: 10, 2: 30})
        self.assertEqual(stats['same_source_references_excluded'], ['same'])
        self.assertEqual(stats['conflicting_query_features_rejected'], 1)
        self.assertEqual(stats['existing_query_point_features_rejected'], 1)
        self.assertEqual(stats['insufficient_vote_features'], 1)
        self.assertEqual(chosen[0]['references'], ['a', 'b'])


class CrossRecordingActualPnP(unittest.TestCase):
    def test_real_fixed_multicamera_pnp_and_full_readonly_report(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.cache') as temporary:
            root = Path(temporary)
            candidate, stage = root/'candidate', root/'raw'
            model = candidate/'sparse/0'
            model.mkdir(parents=True)
            stage.mkdir()
            cams = {i: pc.Camera(camera_id=i, model='SIMPLE_PINHOLE', width=960, height=540,
                                 params=[f, 480., 270.]) for i, f in ((1, 700.), (2, 900.))}
            rng = np.random.default_rng(41)
            xyz = np.column_stack((rng.uniform(-1.8, 1.8, 48), rng.uniform(-1.1, 1.1, 48), rng.uniform(5., 9., 48)))
            names = ['q0.jpg', 'q1.jpg', 'a.jpg', 'b.jpg', 'c.jpg', 'unknown.jpg']
            sources = ['query.mp4', 'query.mp4', 'other_a.mp4', 'other_b.mp4', 'other_a.mp4', 'query.mp4']
            times = [0., 1., 0., 0., 1., 2.]
            truth_t = [np.array([0., 0., 0.]), np.array([.06, 0., 0.]),
                       np.array([-.8, 0., 0.]), np.array([.8, 0., 0.]), np.array([-.4, 0., 0.]),
                       np.array([.12, 0., 0.])]
            records = [dict(name=n, frame=i, time=times[i], source=sources[i], source_id=['query.mp4','other_a.mp4','other_b.mp4'].index(sources[i]))
                       for i,n in enumerate(names)]
            camera_ids = [2, 2, 1, 1, 1, 2]
            all_xy = [cams[camera_ids[i]].img_from_cam(xyz+truth_t[i]).astype(np.float32) for i in range(6)]
            with (model/'cameras.bin').open('wb') as f:
                f.write(struct.pack('<Q', 2))
                for i, cam in cams.items():
                    f.write(struct.pack('<IiQQ', i, 0, cam.width, cam.height))
                    f.write(cam.params.astype('<f8').tobytes())
            with (model/'images.bin').open('wb') as f:
                f.write(struct.pack('<Q', 5))
                for i in range(5):
                    old_t = truth_t[i]+np.array([.25, 0., 0.]) if i<2 else truth_t[i]
                    f.write(struct.pack('<idddddddi', i+1, 1., 0., 0., 0., *old_t, camera_ids[i]))
                    f.write(names[i].encode()+b'\0')
                    data = image([-1]*48 if i<2 else list(range(1,49)))['data']
                    data['xy'] = all_xy[i]
                    f.write(struct.pack('<Q', len(data)))
                    f.write(data.tobytes())
            with (model/'points3D.bin').open('wb') as f:
                f.write(struct.pack('<Q', len(xyz)))
                for i, point in enumerate(xyz):
                    f.write(struct.pack('<QdddBBBdQ', i+1, *point, 100, 110, 120, .2, 3))
                    for ref_id in (3,4,5):
                        f.write(struct.pack('<II', ref_id, i))
            with pc.Database.open(stage/'database.db'):
                pass
            with closing(sqlite3.connect(stage/'database.db')) as db, db:
                for i, cam in cams.items():
                    db.execute('INSERT INTO cameras VALUES(?,?,960,540,?,1)', (i,0,cam.params.tobytes()))
                for i,name in enumerate(names):
                    db.execute('INSERT INTO images VALUES(?,?,?)', (i+1,name,camera_ids[i]))
                    db.execute('INSERT INTO keypoints VALUES(?,48,2,?)', (i+1,all_xy[i].tobytes()))
                pairs = np.column_stack((np.arange(48,dtype=np.uint32),np.arange(48,dtype=np.uint32))).tobytes()
                for qid in (1,2):
                    for rid in (3,4,5):
                        db.execute('INSERT INTO two_view_geometries(pair_id,rows,cols,data,config) VALUES(?,48,2,?,2)',
                                   (qid*probe.PAIR_BASE+rid,pairs))
            for directory in (candidate,stage):
                for filename in ('frames.csv','sources.csv'):
                    with (directory/filename).open('w',encoding='utf-8',newline='') as f:
                        writer=csv.DictWriter(f,fieldnames=['name','frame','time','source','source_id'])
                        writer.writeheader();writer.writerows(records)
            training=[dict(file=s,sampled=sources.count(s)) for s in dict.fromkeys(sources)]
            report=dict(phase='group_joint_complete',numerically_valid=True,registered=5,
                        manifest_hash='tiny_fixture',held_out_sources=['video7.mp4'],training_sources=training,
                        frames_sha256=probe.digest(candidate/'frames.csv'),sources_sha256=probe.digest(candidate/'sources.csv'),
                        model_sha256={p.name:probe.digest(p) for p in model.glob('*.bin')})
            (candidate/'group_intrinsics.json').write_text(json.dumps(report),encoding='utf-8')
            (stage/'inputs.json').write_text(json.dumps(dict(manifest_hash='tiny_fixture',held_out_sources=['video7.mp4'])),encoding='utf-8')
            (stage/'matching.complete').write_text(json.dumps(dict(manifest_hash='tiny_fixture',database_sha256=probe.digest(stage/'database.db'))),encoding='utf-8')
            watched={str(p):probe.digest(p) for p in [*model.glob('*.bin'),stage/'database.db']}
            args=SimpleNamespace(input=candidate,stage=stage,output=root/'report.json',source='query.mp4',start=0.,end=2.,
                                 max_references=10,max_queries=80,minimum_correspondences=30,maximum_point_error=2.)
            output=probe.run(args)
            self.assertEqual(output['sampled_window_rows'],3)
            self.assertEqual(output['fit_returned_count'],2)
            for entry in output['queries'][:2]:
                self.assertEqual(entry['camera']['camera_id'],2)
                self.assertEqual(entry['camera']['params'],[900.,480.,270.])
                self.assertEqual(entry['pnp_inliers'],48)
                self.assertLess(entry['proposed_reprojection']['error_p50_p90_p95_max_px'][0],1e-3)
                self.assertGreater(entry['old_reprojection']['error_p50_p90_p95_max_px'][0],10.)
                self.assertTrue(all(r['source']!='query.mp4' for r in entry['reference_evidence']))
            unknown=output['queries'][2]
            self.assertFalse(unknown['old_registered'])
            self.assertFalse(unknown['fit_returned'])
            self.assertEqual(unknown['reason'],'insufficient_novel_cross_recording_correspondences')
            self.assertIsNone(output['consecutive_window_steps'][1]['proposed'])
            self.assertEqual(json.loads(args.output.read_text(encoding='utf-8')),output)
            self.assertEqual({p:probe.digest(Path(p)) for p in watched},watched)


if __name__ == '__main__':
    unittest.main()
