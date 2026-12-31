"""Bounds for selecting, but never blending, whole maps."""
from unittest import TestCase

from experiments.v9_selection_limit import interval, limits, sources


class SelectionLimit(TestCase):
    def test_both_signs_and_equality(self):
        self.assertEqual(interval(([3, 4], [1, 2]), True), (3, 2, 1))
        self.assertEqual(interval(([1, 2], [4, 3]), False), (2, 3, 1))
        self.assertEqual(interval(([1, 2], [2, 3]), False)[2], 0)
        self.assertLess(interval(([1, 3], [2, 4]), True)[2], 0)

    def test_bounds_and_reader_scope(self):
        values = list(limits(list(sources())))
        self.assertEqual(len(values), 440)
        for r in values:
            if r["gap"] > 0:
                self.assertEqual(r["reachable"], 0)
            self.assertLessEqual(r["gap"], r["matched_gap"])
        for reader, count, gap in (("expected", 94, 21577), ("band_ray", 14, 35913)):
            selected = {(r["scene"], r["metric"]): r for r in values
                        if r["reader"] == reader and r["subset"] == "all"}
            v = selected["1_xyz", "close_count"]
            self.assertEqual(v["candidates"], count)
            self.assertEqual(v["gap"], gap)
            self.assertAlmostEqual(selected["1_xyz", "close"]["gap"], gap * 100 / v["valid"])
            self.assertGreater(selected["1_room", "lpips"]["gap"], .038)
            self.assertGreater(selected["1_desk2", "lpips"]["reachable"], 0)

    def test_reject_row_substitution(self):
        raw = list(sources())
        raw[-1] = raw[0]
        with self.assertRaises(AssertionError):
            list(limits(raw))
