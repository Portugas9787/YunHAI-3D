"""Declared partial coverage must not admit unrelated gaps or lost endpoints."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from builder.multi_geometry import _check_primary_gaps


class DeclaredPrimaryGapTests(unittest.TestCase):
    def setUp(self):
        self.sampled = list(range(101))
        self.covered = [t for t in self.sampled if not 20 <= t <= 40]

    def test_default_rejects_large_gap(self):
        with self.assertRaisesRegex(ValueError, "Missing connected poses"):
            _check_primary_gaps(self.sampled, self.covered)

    def test_declared_interval_allows_only_one_adjacent_sample_on_each_side(self):
        gap, accepted = _check_primary_gaps(self.sampled, self.covered, [(20, 40)])
        self.assertEqual(gap, 22)
        self.assertEqual(len(accepted), 1)
        with self.assertRaisesRegex(ValueError, "Missing connected poses"):
            _check_primary_gaps(self.sampled, [t for t in self.covered if t != 19], [(20, 40)])

    def test_other_undeclared_gap_remains_rejected(self):
        covered = [t for t in self.covered if not 70 <= t <= 80]
        with self.assertRaisesRegex(ValueError, "Missing connected poses"):
            _check_primary_gaps(self.sampled, covered, [(20, 40)])

    def test_declarations_do_not_excuse_missing_start_or_end(self):
        with self.assertRaisesRegex(ValueError, "Missing connected poses"):
            _check_primary_gaps(self.sampled, list(range(5, 101)), [(0, 4)])
        with self.assertRaisesRegex(ValueError, "Missing connected poses"):
            _check_primary_gaps(self.sampled, list(range(96)), [(96, 100)])


if __name__ == "__main__":
    unittest.main()
