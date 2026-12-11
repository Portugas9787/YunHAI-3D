import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments'))


class PartitionTests(unittest.TestCase):
    def setUp(self):
        import build_channel_map_20261208 as build
        self.build = build

    def test_partition_rejects_heldout_source_or_hash_alias(self):
        records = [dict(name='a.jpg', source='route_sample6.mp4')]
        self.build.require_training_partition(records, {'route_sample6.mp4': 'a'}, {'video7.mp4': 'b', 'video8.mp4': 'c'})
        for source, sha in [('video8.mp4', 'a'), ('renamed.mp4', 'c')]:
            with self.assertRaises(ValueError):
                self.build.require_training_partition([dict(name='a.jpg', source=source)], {source: sha}, {'video7.mp4': 'b', 'video8.mp4': 'c'})

    def test_partition_requires_both_exclusions_and_exact_records(self):
        with self.assertRaises(ValueError):
            self.build.require_training_partition([dict(name='a.jpg', source='a')], {'a': '1'}, {'video7.mp4': '2'})
        with self.assertRaises(ValueError):
            self.build.require_training_partition([dict(name='a.jpg', source='a')], {'b': '1'}, {'video7.mp4': '2', 'video8.mp4': '3'})

    def test_new_pairs_do_not_recompute_old_to_old_constraints(self):
        lines = ['a.jpg b.jpg', 'a.jpg n.jpg', 'n.jpg m.jpg', 'b.jpg a.jpg']
        self.assertEqual(self.build.only_new_pairs(lines, {'n.jpg', 'm.jpg'}), ['a.jpg n.jpg', 'm.jpg n.jpg'])

    def test_diagnostic_alignment_recovers_sim3_without_changing_input(self):
        from audit_channel_aisle_20261208 import similarity
        a = np.array([[0.,0.,0.],[1.,0.,0.],[0.,2.,0.],[0.,0.,3.],[1.,2.,3.]])
        saved = a.copy()
        rotation = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        b = 2.7 * a @ rotation.T + [3.,-2.,1.]
        scale, fitted, translation = similarity(a,b)
        np.testing.assert_allclose(scale*a@fitted.T+translation,b,atol=1e-12)
        np.testing.assert_array_equal(a,saved)

    def test_aisle_sections_never_bridge_missing_time_interval(self):
        from audit_channel_aisle_20261208 import east_sections
        paths={'route_sample1.mp4':[(0.,np.array([5.,6.])),(2.,np.array([5.,10.]))],
               'route_sample2.mp4':[(0.,np.array([6.,6.])),(.5,np.array([6.,10.]))]}
        self.assertIsNone(east_sections(paths)['median_separation_x'])

    def test_native_cache_open_preserves_sealed_database_bytes(self):
        import pycolmap as pc
        with tempfile.TemporaryDirectory() as folder:
            source, copy = Path(folder)/'sealed.db', Path(folder)/'native.db'
            with pc.Database.open(source):
                pass
            before = source.read_bytes()
            cache, evidence = self.build.cache_from_disposable_copy(source, copy, set())
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(evidence['sealed_database_sha256'], self.build.digest(source))
            self.assertTrue(copy.is_file())


if __name__ == '__main__':
    unittest.main()
