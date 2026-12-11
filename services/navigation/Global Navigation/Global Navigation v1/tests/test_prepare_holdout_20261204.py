"""Small real SQLite/JPEG fixtures; never open a real reconstruction."""
import csv
from contextlib import closing
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import pycolmap as pc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
MODULE = ROOT / "experiments/prepare_holdout_20261204.py"
if MODULE.exists():
    import prepare_holdout_20261204 as subject
else:
    subject = None


class HoldoutPreparationTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(subject, "Holdout preparation implementation is not present yet")
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "raw"
        self.output = self.root / "training"
        (self.source / "images").mkdir(parents=True)
        sources = ["route_sample1.mp4", "video7.mp4", "other.mp4"]
        records = []
        self.ids = {}
        for sid, source in enumerate(sources):
            for frame in range(2):
                name = f"s{sid}_{frame}.jpg"
                ident = sid * 10 + frame + 1
                self.ids[name] = ident
                records.append(dict(name=name, frame=frame, time=frame * .2, source=source, source_id=sid))
                rng = np.random.default_rng(ident)
                pixels = rng.integers(0, 256, (96, 160, 3), np.uint8)
                cv2.imencode('.jpg', pixels)[1].tofile(self.source / "images" / name)
        self.records = records
        self.hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in sources}
        inputs = dict(version=1, records=records, sources=self.hashes)
        inputs['manifest_hash'] = subject.signature(dict(records=records, sources=self.hashes))
        (self.source / 'inputs.json').write_text(json.dumps(inputs))
        subject.write_records(self.source / 'frames.csv', records)
        subject.write_records(self.source / 'sources.csv', records)
        (self.source / 'matching.complete').write_text(json.dumps(dict(manifest_hash=inputs['manifest_hash'])))
        with pc.Database.open(self.source / 'database.db'):
            pass
        with closing(sqlite3.connect(self.source / 'database.db')) as db, db:
            db.execute('INSERT INTO cameras VALUES(1,0,960,540,?,1)', (np.array([100., 480., 270.]).tobytes(),))
            for row in records:
                ident = self.ids[row['name']]
                keypoints = np.arange(24, dtype=np.float32).reshape(4, 6)
                desc = np.full((4, 128), ident, np.uint8)
                db.execute('INSERT INTO images VALUES(?,?,1)', (ident, row['name']))
                db.execute('INSERT INTO keypoints VALUES(?,4,6,?)', (ident, keypoints.tobytes()))
                db.execute('INSERT INTO descriptors VALUES(?,0,4,128,?)', (ident, desc.tobytes()))
            for a, b in [(1, 21), (1, 11), (11, 12)]:
                pid = min(a, b) * 2147483647 + max(a, b)
                blob = np.array([[0, 1], [2, 3]], np.uint32).tobytes()
                db.execute('INSERT INTO matches VALUES(?,2,2,?)', (pid, blob))
                db.execute('INSERT INTO two_view_geometries(pair_id,rows,cols,data,config) VALUES(?,2,2,?,2)', (pid, blob))
            db.execute('INSERT INTO pose_priors VALUES(1,1,1,0,?,?,?,0)', (b'x', b'y', b'z'))
        self.calibration = self.root / 'pre_v7/sparse/0/cameras.bin'
        self.calibration.parent.mkdir(parents=True)
        self.calibration.write_bytes(struct.pack('<QIiQQddd', 1, 1, 0, 960, 540, 200., 480., 270.))
        self.calibration_manifest = self.calibration.parents[2] / 'frozen.json'
        self.calibration_manifest.write_text(json.dumps(dict(training_sources=[
            dict(file=n, sha256=h) for n, h in self.hashes.items() if n != 'video7.mp4'])))

    def prepare(self):
        return subject.prepare(self.source, self.output, 'video7.mp4', self.calibration,
                               expected_rows=4, expected_sources=2)

    def test_training_subset_keeps_feature_indices_and_excludes_heldout_geometry(self):
        before = subject.digest(self.source / 'database.db')
        self.prepare()
        inputs = json.loads((self.output / 'inputs.json').read_text())
        self.assertEqual(inputs['held_out_sources'], ['video7.mp4'])
        self.assertFalse(inputs['initialized_from_existing_model'])
        self.assertEqual(len(inputs['records']), 4)
        self.assertEqual({r['source_id'] for r in inputs['records']}, {0, 1})
        with closing(sqlite3.connect(self.output / 'database.db')) as db:
            self.assertEqual(dict(db.execute('SELECT name,image_id FROM images')),
                             {n: i for n, i in self.ids.items() if not n.startswith('s1_')})
            self.assertEqual(db.execute('SELECT COUNT(*) FROM matches').fetchone()[0], 1)
            for table in ('two_view_geometries', 'pose_priors', 'rig_sensors'):
                self.assertEqual(db.execute('SELECT COUNT(*) FROM '+table).fetchone()[0], 0)
            self.assertEqual(np.frombuffer(db.execute('SELECT params FROM cameras').fetchone()[0], np.float64)[0], 200.)
        self.assertEqual(subject.digest(self.source / 'database.db'), before)
        self.assertFalse((self.output / 'sparse').exists())
        self.assertFalse((self.output / 'matching.complete').exists())

    def test_pre_v7_calibration_rejects_test_source_dependency(self):
        self.calibration_manifest.write_text(json.dumps(dict(training_sources=[
            dict(file='video7.mp4', sha256=self.hashes['video7.mp4'])])))
        with self.assertRaisesRegex(ValueError, 'held.out|training'):
            self.prepare()

    def test_manifest_or_feature_change_breaks_resume_identity(self):
        self.prepare()
        with closing(sqlite3.connect(self.output / 'database.db')) as db, db:
            db.execute('UPDATE descriptors SET data=? WHERE image_id=1', (bytes(512),))
        with self.assertRaisesRegex(ValueError, 'fingerprint|features'):
            subject.validate_prepared(self.output)

    def test_training_only_retrieval_lists_pending_without_completion(self):
        self.prepare()
        subject.prepare_pairs(self.output)
        pairs = (self.output / 'candidate_pairs.txt').read_text().splitlines()
        self.assertTrue(pairs)
        self.assertFalse(any('s1_' in line for line in pairs))
        self.assertEqual((self.output / 'pending_pairs.txt').read_text(), (self.output / 'candidate_pairs.txt').read_text())
        self.assertFalse((self.output / 'matching.complete').exists())

    def test_matching_completion_requires_all_candidate_attempts(self):
        self.prepare()
        subject.prepare_pairs(self.output)
        with self.assertRaisesRegex(ValueError, 'pending|coverage|verified'):
            subject.write_matching_complete(self.output)

    def test_candidate_query_injection_is_rejected(self):
        self.prepare()
        subject.prepare_pairs(self.output)
        with (self.output / 'candidate_pairs.txt').open('a') as f:
            f.write('s0_0.jpg s1_0.jpg\n')
        with self.assertRaisesRegex(ValueError, 'candidate|hash|training'):
            subject.validate_pairs(self.output)

    def test_retrieval_option_change_rejects_existing_candidates(self):
        self.prepare()
        subject.prepare_pairs(self.output)
        path = self.output / 'pairs.complete'
        mark = json.loads(path.read_text())
        mark['pair_options']['query_stride'] = 99
        path.write_text(json.dumps(mark))
        with self.assertRaisesRegex(ValueError, 'options|candidate|Candidate'):
            subject.validate_pairs(self.output)

    def complete_empty_attempts(self):
        self.prepare()
        subject.prepare_pairs(self.output)
        inputs = subject.load(self.output / 'inputs.json')
        subject.save_json(self.output / 'matching.request.json', dict(
            manifest_hash=inputs['manifest_hash'],
            candidate_sha256=subject.digest(self.output / 'candidate_pairs.txt'),
            verification_policy=subject.verification_policy(), camera_prior=inputs['calibration']))
        with closing(sqlite3.connect(self.output / 'database.db')) as db, db:
            for pid in subject.validate_pairs(self.output):
                db.execute('INSERT INTO two_view_geometries(pair_id,rows,cols,data,config) VALUES(?,0,2,?,0)', (pid, b''))
        return subject.write_matching_complete(self.output)

    def test_complete_zero_inlier_attempts_are_honest_and_resumable(self):
        complete = self.complete_empty_attempts()
        marker = self.output / 'matching.complete'
        before = marker.read_bytes()
        self.assertEqual(complete['usable_verified_pairs'], 0)
        self.assertGreater(complete['candidate_pairs'], 0)
        self.assertEqual(subject.match(self.output), complete)
        self.assertEqual(marker.read_bytes(), before)

    def test_completed_database_change_cannot_be_resigned(self):
        self.complete_empty_attempts()
        marker = self.output / 'matching.complete'
        before = marker.read_bytes()
        with closing(sqlite3.connect(self.output / 'database.db')) as db, db:
            db.execute('UPDATE two_view_geometries SET config=3')
        with self.assertRaisesRegex(ValueError, 'changed|hash|complete'):
            subject.match(self.output)
        self.assertEqual(marker.read_bytes(), before)

    def test_changed_training_jpeg_is_rejected(self):
        self.prepare()
        target = self.output / 'images/s0_0.jpg'
        target.unlink()
        target.write_bytes(b'changed image')
        with self.assertRaisesRegex(ValueError, 'JPEG hash'):
            subject.validate_prepared(self.output)


if __name__ == '__main__':
    unittest.main()
