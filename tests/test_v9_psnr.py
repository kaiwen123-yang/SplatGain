"""Preserve published numbers without making textual verification tolerant."""
from decimal import localcontext, ROUND_DOWN
from unittest import TestCase

from experiments.v9_psnr import pooled_psnr


class Psnr(TestCase):
    def test_history_and_context(self):
        pooled_psnr.cache_clear()
        with localcontext() as outer:
            outer.prec = 4
            outer.rounding = ROUND_DOWN
            result = pooled_psnr(1067212800, 935151679126)
            self.assertEqual(outer.prec, 4)
            self.assertEqual(outer.rounding, ROUND_DOWN)
        self.assertEqual(result, 18.70449328337704)

    def test_ratios(self):
        self.assertEqual(pooled_psnr(1, 255**2), 0.)
        self.assertEqual(pooled_psnr(100, 255**2), 20.)
        self.assertEqual(pooled_psnr(101, 1234), pooled_psnr(404, 4936))

    def test_reject_nonfinite_inputs(self):
        for wrong in (float("nan"), float("inf"), 1.0, True):
            with self.assertRaises(TypeError):
                pooled_psnr(wrong, 255**2)
        for row in ((0, 5), (8, 0), (-1, 1), (1, -1)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                pooled_psnr(*row)
