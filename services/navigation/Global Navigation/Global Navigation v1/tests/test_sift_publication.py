import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'app'))
from builder.sift_cache import prepare_sift_cache


class SiftPublicationTests(unittest.TestCase):
    def test_publish_under_long_project_path(self):
        parent=ROOT/'.cache/test-publication'
        parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            stage=Path(tmp)/'reconstruction'
            stage.mkdir()
            model=stage/'sparse/0'
            model.mkdir(parents=True)
            (stage/'database.db').write_bytes(b'fixture database identity')
            (stage/'frozen.json').write_text('{}',encoding='utf-8')
            features=np.random.default_rng(44).uniform(0,255,(32,128)).astype(np.float32)
            xyz=np.zeros((32,3),np.float64)
            refs=[('r000.jpg',np.arange(32,dtype=np.int32),features.astype(np.uint8))]
            index=cv2.flann_Index(features,dict(algorithm=1,trees=4))
            with patch('builder.sift_features.load_map',return_value=(None,xyz,features,index,refs)):
                output=prepare_sift_cache(stage,model)
            self.assertTrue((output/'index.json').is_file())
            self.assertEqual(len(json.loads((output/'index.json').read_bytes())['key']),64)
            self.assertEqual(prepare_sift_cache(stage,model),output)


if __name__=='__main__':
    unittest.main()
