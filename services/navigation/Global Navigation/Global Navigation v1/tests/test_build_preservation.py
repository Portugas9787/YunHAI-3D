import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('global_map_entry',ROOT/'map.py')
entry=importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


class BuildPreservationTests(unittest.TestCase):
    def test_failed_geometry_remains_available(self):
        cache=ROOT/'.cache'
        cache.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as parent:
            with self.assertRaisesRegex(ValueError,'geometry rejected'):
                with entry.building_directory(parent) as stage:
                    (stage/'evidence.txt').write_text('keep this reconstruction')
                    raise ValueError('geometry rejected')
            saved=list(Path(parent).glob('.failed-*'))
            self.assertEqual(len(saved),1)
            self.assertEqual((saved[0]/'evidence.txt').read_text(),'keep this reconstruction')

    def test_success_removes_only_its_temporary_directory(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'.cache') as parent:
            sentinel=Path(parent)/'unrelated.txt'
            sentinel.write_text('preserve')
            with entry.building_directory(parent) as stage:
                (stage/'temporary.txt').write_text('temporary')
            self.assertFalse(stage.exists())
            self.assertEqual(sentinel.read_text(),'preserve')


if __name__=='__main__':
    unittest.main()
