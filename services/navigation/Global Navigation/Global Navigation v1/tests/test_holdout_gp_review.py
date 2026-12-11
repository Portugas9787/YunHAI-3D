"""Review fixtures for the GP handoff; metadata/SQLite only, never a model solve."""
from collections import Counter
from contextlib import closing
import csv
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import unittest

import cv2
import numpy as np
import pycolmap as pc

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
import position_holdout_20261204 as gp
import prepare_holdout_20261204 as preparation


class HoldoutGPHandoffReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory(dir=ROOT/'.cache')
        cls.root=Path(cls.temporary.name).resolve()
        assert cls.root.is_relative_to((ROOT/'.cache').resolve())
        (cls.root/'images').mkdir()
        template=cls.root/'template.jpg'
        template.write_bytes(cv2.imencode('.jpg',np.zeros((540,960,3),np.uint8))[1].tobytes())
        records=[]
        for sid,source in enumerate(gp.TRAINING):
            for frame in range(306 if sid<4 else 305):
                ident=len(records)+1
                name=f'train_{ident:05d}.jpg'
                records.append(dict(name=name,frame=frame,time=frame*.25,source=source,source_id=sid))
                try:
                    os.link(template,cls.root/'images'/name)
                except OSError:
                    shutil.copyfile(template,cls.root/'images'/name)
        cls.records=records
        assert len(records)==4884
        for name in ('frames.csv','sources.csv'):preparation.write_records(cls.root/name,records)
        with pc.Database.open(cls.root/'database.db'):pass
        keypoints=np.column_stack((np.arange(16,dtype=np.float32)+100,np.ones(16,dtype=np.float32)*100)).tobytes()
        descriptors=np.zeros((16,128),dtype=np.uint8).tobytes()
        matches=np.column_stack((np.arange(15,dtype=np.uint32),np.arange(15,dtype=np.uint32))).tobytes()
        with closing(sqlite3.connect(cls.root/'database.db')) as db, db:
            db.execute('INSERT INTO cameras VALUES(1,0,960,540,?,1)',(np.array([856.7547169811321,480.,270.]).tobytes(),))
            db.execute('INSERT INTO rigs VALUES(1,1,0)')
            for ident,row in enumerate(records,1):
                db.execute('INSERT INTO images VALUES(?,?,1)',(ident,row['name']))
                db.execute('INSERT INTO keypoints VALUES(?,16,2,?)',(ident,keypoints))
                db.execute('INSERT INTO descriptors VALUES(?,0,16,128,?)',(ident,descriptors))
                db.execute('INSERT INTO frames VALUES(?,1)',(ident,))
                db.execute('INSERT INTO frame_data VALUES(?,?,1,0)',(ident,ident))
            for a,b in ((1,2),(1,3),(2,3)):
                db.execute('INSERT INTO two_view_geometries(pair_id,rows,cols,data,config) VALUES(?,15,2,?,2)',
                           (a*2147483647+b,matches))
        counts=dict(Counter(r['source'] for r in records))
        inputs=dict(manifest_hash='small-review-fixture',records=records,held_out_sources=['video7.mp4'],
            initialized_from_existing_model=False,held_out_sample_names=['s7_000000.jpg'],
            sources={source:'training-source-hash' for source in gp.TRAINING},calibration={'fixture':True},
            training_sources=[dict(file=source,sampled=count) for source,count in counts.items()])
        preparation.save_json(cls.root/'inputs.json',inputs)
        image_hash=preparation.digest(template)
        preparation.save_json(cls.root/'image_hashes.json',{r['name']:image_hash for r in records})
        mark=dict(manifest_hash=inputs['manifest_hash'],sampled=4884,source_count=16,held_out_sources=['video7.mp4'],
            feature_fingerprint=preparation.feature_fingerprint(cls.root/'database.db',{r['name'] for r in records}),
            inputs_sha256=preparation.digest(cls.root/'inputs.json'),frames_sha256=preparation.digest(cls.root/'frames.csv'),
            sources_sha256=preparation.digest(cls.root/'sources.csv'),image_hashes_sha256=preparation.digest(cls.root/'image_hashes.json'))
        preparation.save_json(cls.root/'preparation.complete',mark)
        lines=[f'{records[a-1]["name"]} {records[b-1]["name"]}' for a,b in ((1,2),(1,3),(2,3))]
        (cls.root/'candidate_pairs.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        preparation.save_json(cls.root/'pairs.complete',dict(manifest_hash=inputs['manifest_hash'],candidate_count=3,
            candidate_sha256=preparation.digest(cls.root/'candidate_pairs.txt'),pair_options=preparation.PAIR_OPTIONS,
            retrieval_function_sha256=preparation.signature(preparation.inspect.getsource(preparation.geometry._make_pairs))))
        preparation.save_json(cls.root/'matching.request.json',dict(manifest_hash=inputs['manifest_hash'],
            candidate_sha256=preparation.digest(cls.root/'candidate_pairs.txt'),verification_policy=preparation.verification_policy(),
            camera_prior=inputs['calibration']))
        preparation.write_matching_complete(cls.root)
        # Source preparation's stricter validator accepts this lightweight fixture.
        preparation.validate_prepared(cls.root)
        gp.validate_input(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_completed_geometry_change_is_not_rebaselined_by_gp(self):
        database=self.root/'database.db'
        try:
            with closing(sqlite3.connect(database)) as db, db:
                db.execute('UPDATE two_view_geometries SET config=3 WHERE pair_id=?',(2147483647+2,))
            with self.assertRaises((ValueError,RuntimeError)):
                gp.validate_input(self.root)
        finally:
            with closing(sqlite3.connect(database)) as db, db:
                db.execute('UPDATE two_view_geometries SET config=2 WHERE pair_id=?',(2147483647+2,))
            # SQLite's header changes even when the logical contents are restored;
            # keep this fixture's declared completion in sync for the next test.
            complete=preparation.load(self.root/'matching.complete')
            complete['database_sha256']=preparation.digest(database)
            preparation.save_json(self.root/'matching.complete',complete)

    def test_source_label_change_is_not_rebaselined_by_gp(self):
        path=self.root/'frames.csv';before=path.read_bytes()
        changed=[dict(r) for r in self.records];changed[0]['source_id']=999
        try:
            preparation.write_records(path,changed)
            with self.assertRaises((ValueError,RuntimeError)):
                gp.validate_input(self.root)
        finally:
            path.write_bytes(before)


if __name__=='__main__':unittest.main()
