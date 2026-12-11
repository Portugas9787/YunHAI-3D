"""Small SQLite fixtures exercise feature-ID reuse, not reconstruction quality."""
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1]/'experiments/build_all_videos_20261203.py'
spec = importlib.util.spec_from_file_location('all_videos_experiment', SCRIPT)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def database(path=':memory:'):
    db = sqlite3.connect(path)
    db.executescript('''
      CREATE TABLE cameras(camera_id INTEGER PRIMARY KEY,model INTEGER,width INTEGER,height INTEGER,params BLOB,prior_focal_length INTEGER);
      CREATE TABLE images(image_id INTEGER PRIMARY KEY,name TEXT UNIQUE,camera_id INTEGER);
      CREATE TABLE rigs(rig_id INTEGER PRIMARY KEY,ref_sensor_id INTEGER,ref_sensor_type INTEGER);
      CREATE TABLE frames(frame_id INTEGER PRIMARY KEY,rig_id INTEGER);
      CREATE TABLE frame_data(frame_id INTEGER,data_id INTEGER,sensor_id INTEGER,sensor_type INTEGER);
      CREATE TABLE keypoints(image_id INTEGER PRIMARY KEY,rows INTEGER,cols INTEGER,data BLOB);
      CREATE TABLE descriptors(image_id INTEGER PRIMARY KEY,type INTEGER,rows INTEGER,cols INTEGER,data BLOB);
    ''')
    db.execute('INSERT INTO cameras VALUES(1,0,960,540,?,0)', (np.array([850.,480.,270.]).tobytes(),))
    db.execute('INSERT INTO rigs VALUES(1,1,0)')
    return db


def feature(db, ident, name, *, empty=False):
    db.execute('INSERT INTO images VALUES(?,?,1)', (ident,name))
    xy = None if empty else np.array([[20.,30.,1.,0.,0.,1.]],np.float32).tobytes()
    desc = None if empty else bytes(range(128))
    db.execute('INSERT INTO keypoints VALUES(?,?,6,?)', (ident,0 if empty else 1,xy))
    db.execute('INSERT INTO descriptors VALUES(?,0,?,128,?)', (ident,0 if empty else 1,desc))


class RawFeatureImportTests(unittest.TestCase):
    def test_remaps_ids_and_rerun_does_not_duplicate_frame(self):
        with database() as source, database() as destination:
            feature(source,7,'new.jpg')
            feature(destination,7,'old.jpg')
            destination.execute('INSERT INTO frames VALUES(50,1)')
            first = experiment.import_raw_features(source,destination,['new.jpg'])
            self.assertEqual(first[0]['image_id'],8)
            self.assertEqual(destination.execute('SELECT * FROM frame_data').fetchall(),[(51,8,1,0)])
            self.assertEqual(experiment.import_raw_features(source,destination,['new.jpg']),first)
            self.assertEqual(destination.execute('SELECT count(*) FROM frame_data').fetchone()[0],1)

    def test_rerun_rejects_changed_descriptor_bytes(self):
        with database() as source, database() as destination:
            feature(source,7,'new.jpg')
            experiment.import_raw_features(source,destination,['new.jpg'])
            source.execute('UPDATE descriptors SET data=?',(bytes(128),))
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                experiment.import_raw_features(source,destination,['new.jpg'])

    def test_empty_feature_frame_remains_in_manifest_database(self):
        with database() as source, database() as destination:
            feature(source,7,'empty.jpg',empty=True)
            self.assertEqual(experiment.import_raw_features(source,destination,['empty.jpg'])[0]['keypoints'],0)
            self.assertEqual(destination.execute('SELECT count(*) FROM images').fetchone()[0],1)

    def test_rejects_source_pixel_coordinates_outside_baseline_frame(self):
        with database() as source, database() as destination:
            feature(source,7,'new.jpg')
            source.execute('UPDATE keypoints SET data=?',(np.array([[960.,30.,1.,0.,0.,1.]],np.float32).tobytes(),))
            with self.assertRaisesRegex(ValueError,'pixel-coordinate'):
                experiment.import_raw_features(source,destination,['new.jpg'])
            self.assertEqual(destination.execute('SELECT count(*) FROM images').fetchone()[0],0)

    def test_preflight_rejects_incomplete_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'database.db'
            with database(path) as source:
                source.execute("INSERT INTO images VALUES(7,'pending.jpg',1)")
            source.close()
            with self.assertRaisesRegex(ValueError,'not complete'):
                experiment.feature_fingerprint(path,{'pending.jpg'})

    def test_fingerprint_survives_sqlite_storage_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'database.db'
            with database(path) as source:
                feature(source,7,'new.jpg')
            source.close()
            before=experiment.feature_fingerprint(path,{'new.jpg'})
            with sqlite3.connect(path) as source:
                source.execute('PRAGMA user_version=123')
            source.close()
            self.assertEqual(experiment.feature_fingerprint(path,{'new.jpg'}),before)


if __name__ == '__main__':
    unittest.main()
