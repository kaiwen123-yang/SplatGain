"""Independent checks of pooled paired-event counters, SSIM and masks."""
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splatgain.real.metrics import aggregate_views, evaluate_view


def measure(x, y, z, mask=None, **options):
    black = np.zeros(np.shape(z) + (3,))
    return evaluate_view(x, y, z, black, black, black, mask, **options)


class EventMetricTests(unittest.TestCase):
    def test_all_transitions_and_counts(self):
        levels = np.array([0.5, 1, 1.5, np.inf])
        x, y = np.meshgrid(levels, levels, indexing="ij")
        views = measure(x, y, np.ones_like(x))
        full = views["regions"]["full"]
        self.assertEqual(full["transitions"], [[1] * 4] * 4)
        self.assertEqual(full["valid_depth"], 16)
        self.assertEqual(full["common_hits"], 9)
        self.assertEqual((full["gain_count"], full["harm_count"], full["net_count"]), (3, 3, 0))
        self.assertEqual(full["harm_given_correct"], 0.75)
        self.assertEqual(full["gain"], 3 / 16)
        self.assertEqual(full["old"]["miss_rate"], 0.25)
        self.assertAlmostEqual(full["new"]["mae_m"], 1 / 3)
        json.dumps(views, allow_nan=False)

    def test_paired_denominators_and_tolerance(self):
        x = [[1, 1.25, 2.5, np.inf, 0, np.nan]]
        y = [[0.875, 1.125, np.inf, 1, 0, np.nan]]
        z = [[1, 1, 1, 1, 0, np.nan]]
        m = measure(x, y, z, tol=0.125)["regions"]["full"]
        self.assertEqual(m["valid_depth"], 4)
        self.assertEqual(m["pixels"], 6)
        self.assertEqual(m["gain"], 0.5)
        self.assertEqual(m["harm"], 0)
        self.assertEqual(m["net"], m["new"]["correct_rate"] - m["old"]["correct_rate"])
        self.assertAlmostEqual(m["old"]["mae_m"], 1.75 / 3)
        self.assertAlmostEqual(m["new"]["mae_m"], 0.25 / 3)
        self.assertAlmostEqual(m["old"]["common_mae_m"], 0.125)
        self.assertAlmostEqual(m["new"]["common_mae_m"], 0.125)
        self.assertEqual(m["common_hits"], 2)

    def test_region_geometry_and_unavailable(self):
        z = np.array([[1., 1., 2.], [1., 0., 2.], [1., 1., 2.]])
        mask = np.zeros(z.shape, bool)
        mask[0, 0] = True
        x = np.ones_like(z)
        y = x.copy()
        y[0, 1] = np.inf
        r = measure(x, y, z, mask, ring_px=1)["regions"]
        self.assertEqual(r["object"]["pixels"], 1)
        self.assertEqual(r["ring"]["pixels"], 3)
        self.assertEqual(r["ring"]["valid_depth"], 2)
        self.assertEqual(r["ring"]["harm_count"], 1)
        self.assertEqual(r["edge"]["valid_depth"], 4)
        self.assertEqual(r["non_edge"]["valid_depth"], 4)
        self.assertEqual(r["edge"]["harm_count"], 1)
        empty = measure(x, y, z, np.zeros_like(mask))["regions"]
        self.assertEqual(empty["object"]["status"], "empty_region")
        self.assertEqual(empty["ring"]["status"], "empty_region")
        self.assertEqual(measure(x, y, z)["regions"]["object"]["status"], "no_mask")

    def test_no_depth_and_all_misses(self):
        z = [[0., np.nan, np.inf]]
        unknown = measure(z, z, z)
        r = unknown["regions"]["full"]
        self.assertEqual(r["status"], "no_valid_depth")
        self.assertEqual(r["valid_depth"], 0)
        self.assertIsNone(r["gain"])
        self.assertIsNone(r["new"]["mae_m"])
        self.assertEqual(r["new"]["ssim"], 1.0)
        self.assertIsNone(r["new"]["psnr_db"])
        self.assertTrue(r["new"]["rgb_exact"])
        misses = measure([[np.inf]], [[np.inf]], [[1.]])["regions"]["full"]
        self.assertEqual(misses["old"]["miss_rate"], 1)
        self.assertIsNone(misses["old"]["mae_m"])
        self.assertIsNone(misses["harm_given_correct"])
        self.assertIsNone(misses["new"]["common_mae_m"])
        json.dumps(unknown, allow_nan=False)

    def test_pool_sums_and_json_roundtrip(self):
        z = np.ones((1, 3))
        rgb = np.zeros((1, 3, 3))
        a = evaluate_view(z, z, z, rgb, rgb, rgb)
        b = evaluate_view([[1.]], [[2.]], [[1.]], rgb[:, :1],
                          rgb[:, :1] + 1, rgb[:, :1], np.array([[True]]))
        pooled = aggregate_views(json.loads(json.dumps([a, b], allow_nan=False)))
        r = pooled["regions"]["full"]
        self.assertEqual(pooled["views"], 2)
        self.assertEqual(pooled["regions"]["object"]["available_views"], 1)
        self.assertEqual(r["net"], -0.25)
        self.assertEqual(r["new"]["mae_m"], 0.25)
        self.assertAlmostEqual(r["new"]["psnr_db"], 10 * math.log10(4))
        self.assertAlmostEqual(r["new"]["ssim"], (3 + 0.0001 / 1.0001) / 4)
        self.assertEqual(aggregate_views([pooled]), pooled)
        self.assertEqual(aggregate_views([b, a]), pooled)
        with self.assertRaises(ValueError):
            aggregate_views([a, measure(z, z, z, tol=0.3)])
        with self.assertRaises(ValueError):
            aggregate_views([])

    def test_ssim_at_center(self):
        rng = np.random.default_rng(3)
        x, y = rng.random((2, 11, 11, 3))
        mask = np.zeros((11, 11), bool)
        mask[5, 5] = True
        z = np.ones((11, 11))
        r = evaluate_view(z, z, z, x, y, y, mask)["regions"]["object"]
        grid = np.arange(-5, 6, dtype=float)
        window = np.exp(-(grid[:, None]**2 + grid[None, :]**2) / 4.5)
        w = (window / window.sum())[:, :, None]
        mx, my = (np.sum(w * image, (0, 1)) for image in (x, y))
        vx, vy = (np.sum(w * image**2, (0, 1)) for image in (x - mx, y - my))
        cov = np.sum(w * (x - mx) * (y - my), (0, 1))
        expected = ((2 * mx * my + 0.0001) * (2 * cov + 0.0009)
                    / ((mx * mx + my * my + 0.0001) * (vx + vy + 0.0009)))
        self.assertAlmostEqual(r["old"]["ssim"], expected.mean(), places=12)

    def test_fail_closed_on_invalid_input(self):
        for x in (0., -1., -np.inf, np.nan):
            with self.assertRaises(ValueError):
                measure([[x]], [[1.]], [[1.]])
        with self.assertRaises(ValueError):
            measure([[1., 1.]], [[1.]], [[1.]])
        with self.assertRaises(ValueError):
            measure([[1.]], [[1.]], [[1.]], [[1]])
        with self.assertRaises(ValueError):
            measure([[1.]], [[1.]], [[1.]], ring_px=-1)
        with self.assertRaises(ValueError):
            x = np.ones((1, 1, 3))
            evaluate_view([[1.]], [[1.]], [[1.]], x * 255, x, x)


if __name__ == "__main__":
    unittest.main()
