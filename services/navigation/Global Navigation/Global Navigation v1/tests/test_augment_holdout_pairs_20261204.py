"""Synthetic SQLite fixtures only; never open the active holdout stage."""
from contextlib import closing
import importlib.util
import inspect
from pathlib import Path
import sqlite3
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))
sys.path.insert(0, str(ROOT / 'tests'))
import prepare_holdout_20261204 as prep
import test_prepare_holdout_20261204 as fixtures


class AugmentationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.HoldoutPreparationTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.prepare()
        self.parent = self.fixture.output
        self.output = self.fixture.root / 'augmented'
        self.base_pair = 1 * prep.PAIR_BASE + 2
        self.extra_pair = 1 * prep.PAIR_BASE + 21
        (self.parent / 'candidate_pairs.txt').write_text('s0_0.jpg s0_1.jpg\n', encoding='utf-8')
        inputs = prep.load(self.parent / 'inputs.json')
        prep.save_json(self.parent / 'pairs.complete', dict(manifest_hash=inputs['manifest_hash'],
            candidate_count=1, candidate_sha256=prep.digest(self.parent / 'candidate_pairs.txt'),
            retrieval_function_sha256=prep.signature(inspect.getsource(prep.geometry._make_pairs)),
            pair_options=prep.PAIR_OPTIONS, idf_fit_sources='training_only', sampled=4,
            held_out_sources=['video7.mp4']))
        prep.save_json(self.parent / 'matching.request.json', dict(manifest_hash=inputs['manifest_hash'],
            candidate_sha256=prep.digest(self.parent / 'candidate_pairs.txt'),
            verification_policy=prep.verification_policy(), camera_prior=inputs['calibration']))
        with closing(sqlite3.connect(self.parent / 'database.db')) as db, db:
            db.execute('INSERT INTO matches VALUES(?,0,2,?)', (self.base_pair, b''))
            db.execute('INSERT INTO two_view_geometries(pair_id,rows,cols,data,config) VALUES(?,0,2,?,0)',
                       (self.base_pair, b''))
        prep.write_matching_complete(self.parent)

    def tool(self):
        path = ROOT / 'experiments/augment_holdout_pairs_20261204.py'
        self.assertTrue(path.is_file(), 'bounded raw-positive augmentation is not implemented')
        spec = importlib.util.spec_from_file_location('augment_holdout_pairs_20261204', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def snapshot(self):
        return {str(p.relative_to(self.parent)):(prep.digest(p), p.stat().st_mtime_ns)
                for p in self.parent.rglob('*') if p.is_file()}

    def test_reproduces_missing_raw_pair_then_unions_it_without_mutating_parent(self):
        base = prep.validate_pairs(self.parent)
        self.assertEqual(set(base), {self.base_pair})
        with closing(sqlite3.connect(self.parent / 'database.db')) as db:
            self.assertEqual(db.execute('SELECT rows FROM matches WHERE pair_id=?', (self.extra_pair,)).fetchone()[0], 2)
            self.assertIsNone(db.execute('SELECT pair_id FROM two_view_geometries WHERE pair_id=?', (self.extra_pair,)).fetchone())
        before = self.snapshot()
        subject = self.tool()
        result = subject.prepare(self.parent, self.output)
        self.assertEqual(result['added_count'], 1)
        self.assertEqual(set(prep.validate_pairs(self.output)), {self.base_pair, self.extra_pair})
        self.assertEqual(prep.pending_pairs(self.output), ['s0_0.jpg s2_0.jpg'])
        self.assertEqual(prep.digest(self.output / 'database.db'), prep.digest(self.parent / 'database.db'))
        self.assertFalse((self.output / 'matching.complete').exists())
        self.assertEqual(self.snapshot(), before)
        subject.prepare(self.parent, self.output)  # Read-only validation resume.
        self.assertEqual(self.snapshot(), before)

    def test_missing_zero_raw_match_is_not_added(self):
        # Construct a fresh completed parent reflecting an additional failed raw pair.
        with closing(sqlite3.connect(self.parent / 'database.db')) as db, db:
            db.execute('INSERT INTO matches VALUES(?,0,2,?)', (2*prep.PAIR_BASE+22, b''))
        complete = prep.load(self.parent / 'matching.complete')
        complete['database_sha256'] = prep.digest(self.parent / 'database.db')
        prep.save_json(self.parent / 'matching.complete', complete)
        self.tool().prepare(self.parent, self.output)
        self.assertEqual(set(prep.validate_pairs(self.output)), {self.base_pair, self.extra_pair})

    def test_modified_parent_or_inherited_geometry_is_rejected(self):
        subject = self.tool()
        subject.prepare(self.parent, self.output)
        with closing(sqlite3.connect(self.output / 'database.db')) as db, db:
            db.execute('UPDATE two_view_geometries SET config=3')
        with self.assertRaisesRegex(ValueError, 'inherited|geometry'):
            prep.validate_pairs(self.output)
        # Parent changed after snapshot must never be silently re-bound.
        (self.parent / 'matching.complete').write_text('{}')
        with self.assertRaises((ValueError, KeyError)):
            subject.prepare(self.parent, self.output)

    def test_completion_is_new_and_parent_stays_sealed(self):
        subject = self.tool()
        before = self.snapshot()
        subject.prepare(self.parent, self.output)
        observed = []
        def fake_verify(database, options, pairing, verification, **kwargs):
            stage, pairfile = Path(database).parent, Path(pairing.match_list_path)
            observed.extend(prep.pair_ids(stage, pairfile))
            with closing(sqlite3.connect(stage / 'database.db')) as db, db:
                for pid in observed:
                    db.execute('INSERT INTO two_view_geometries(pair_id,rows,cols,data,config) VALUES(?,0,2,?,0)', (pid, b''))
        with patch.object(prep.geometry.pc, 'match_image_pairs', side_effect=fake_verify):
            completed = prep.match(self.output)
        self.assertEqual(observed, [self.extra_pair])
        self.assertEqual(completed['candidate_pairs'], 2)
        self.assertIn('augmentation_sha256', completed)
        self.assertNotEqual(completed['database_sha256'], prep.load(self.parent / 'matching.complete')['database_sha256'])
        self.assertEqual(self.snapshot(), before)
        sealed = (self.output / 'matching.complete').read_bytes()
        with closing(sqlite3.connect(self.output / 'database.db')) as db, db:
            db.execute('UPDATE two_view_geometries SET config=3 WHERE pair_id=?', (self.extra_pair,))
        with self.assertRaisesRegex(ValueError, 'changed|hash|complete'):
            subject.prepare(self.parent, self.output)
        with self.assertRaisesRegex(ValueError, 'changed|hash|complete'):
            prep.match(self.output)
        self.assertEqual((self.output / 'matching.complete').read_bytes(), sealed)

    def test_rehashed_incomplete_union_and_changed_raw_indices_are_rejected(self):
        subject = self.tool()
        subject.prepare(self.parent, self.output)
        candidate = self.output/'candidate_pairs.txt'
        original = candidate.read_bytes()
        candidate.write_text('s0_0.jpg s0_1.jpg\n', encoding='utf-8')
        mark = prep.load(self.output/'pairs.complete')
        mark.update(candidate_count=1, candidate_sha256=prep.digest(candidate))
        prep.save_json(self.output/'pairs.complete', mark)
        with self.assertRaisesRegex(ValueError, 'union|omits'):
            prep.validate_pairs(self.output)
        candidate.write_bytes(original)
        mark.update(candidate_count=2, candidate_sha256=prep.digest(candidate))
        prep.save_json(self.output/'pairs.complete', mark)
        with closing(sqlite3.connect(self.output/'database.db')) as db, db:
            db.execute('UPDATE matches SET data=? WHERE pair_id=?', (bytes(16), self.extra_pair))
        with self.assertRaisesRegex(ValueError, 'Raw pair indices'):
            prep.validate_pairs(self.output)

    def test_native_verifier_low_count_records_controlled_clear(self):
        subject = self.tool()
        before = self.snapshot()
        subject.prepare(self.parent, self.output)
        completed = prep.match(self.output)  # One synthetic pair, only two raw correspondences.
        self.assertEqual(completed['candidate_pairs'], 2)
        self.assertEqual(completed['usable_verified_pairs'], 0)
        self.assertEqual(completed['raw_matches_transition']['changed_pair_count'], 1)
        self.assertEqual(completed['raw_matches_transition']['changed_pairs'][0]['before_rows'], 2)
        self.assertEqual(prep.pending_pairs(self.output), [])
        self.assertEqual(self.snapshot(), before)

    def test_native_verifier_keeps_strong_cached_matches_and_rejects_outliers(self):
        import numpy as np
        rng=np.random.default_rng(81)
        xyz=rng.uniform([-1.,-.8,3.],[1.,.8,7.],(70,3))
        with closing(sqlite3.connect(self.parent/'database.db')) as db,db:
            for ident,shift in ((1,0.),(21,-.5)):
                points=xyz.copy();points[:,0]+=shift
                uv=(points[:,:2]/points[:,2:]*200+[480,270]).astype(np.float32)
                desc=rng.integers(0,256,(70,128),np.uint8)
                db.execute('UPDATE keypoints SET rows=70,cols=2,data=? WHERE image_id=?',(uv.tobytes(),ident))
                db.execute('UPDATE descriptors SET rows=70,data=? WHERE image_id=?',(desc.tobytes(),ident))
            matches=np.column_stack([np.arange(70),np.r_[np.arange(60),np.roll(np.arange(60,70),3)]]).astype(np.uint32)
            db.execute('UPDATE matches SET rows=70,data=? WHERE pair_id=?',(matches.tobytes(),self.extra_pair))
        # This fixture's completed parent is constructed after its synthetic observations.
        mark=prep.load(self.parent/'preparation.complete')
        mark['feature_fingerprint']=prep.feature_fingerprint(self.parent/'database.db',
            {r['name'] for r in prep.load(self.parent/'inputs.json')['records']})
        prep.save_json(self.parent/'preparation.complete',mark)
        complete=prep.load(self.parent/'matching.complete')
        complete.update(feature_fingerprint=mark['feature_fingerprint'],database_sha256=prep.digest(self.parent/'database.db'))
        prep.save_json(self.parent/'matching.complete',complete)
        subject=self.tool();before=self.snapshot()
        subject.prepare(self.parent,self.output)
        result=prep.match(self.output)
        transition=result['raw_matches_transition']
        self.assertEqual(transition['changed_pair_count'],0)
        self.assertEqual(transition['before_sha256'],transition['after_sha256'])
        with subject.immutable(self.output/'database.db') as db:
            inliers=db.execute('SELECT rows FROM two_view_geometries WHERE pair_id=?',(self.extra_pair,)).fetchone()[0]
        self.assertGreaterEqual(inliers,55)
        self.assertLess(inliers,70)
        self.assertEqual(self.snapshot(),before)


if __name__ == '__main__':
    unittest.main()
