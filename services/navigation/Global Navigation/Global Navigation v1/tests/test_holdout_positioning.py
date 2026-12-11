import importlib.util
from pathlib import Path
import unittest

SPEC=importlib.util.spec_from_file_location('holdout_gp',Path(__file__).resolve().parents[1]/'experiments/position_holdout_20261204.py')
module=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)

class PartitionTests(unittest.TestCase):
    def test_query_or_old_model_initialization_is_rejected(self):
        for report in ({'held_out_sources':[],'initialized_from_existing_model':False},
                       {'held_out_sources':['video7.mp4'],'initialized_from_existing_model':True}):
            with self.assertRaises(ValueError):module.require_training_origin(report)
        module.require_training_origin(dict(held_out_sources=['video7.mp4'],initialized_from_existing_model=False))

    def test_gp_never_includes_query_or_hidden_ba(self):
        with self.assertRaises(ValueError):module.training_options(['s7_000001.jpg'])
        opts=module.training_options(['training.jpg'])
        self.assertEqual(list(opts.image_names),['training.jpg'])
        self.assertTrue(opts.mapper.skip_bundle_adjustment)
        self.assertTrue(opts.mapper.skip_retriangulation)
        self.assertFalse(opts.mapper.skip_global_positioning)
        self.assertFalse(opts.mapper.global_positioning.use_gpu)

if __name__=='__main__':unittest.main()
