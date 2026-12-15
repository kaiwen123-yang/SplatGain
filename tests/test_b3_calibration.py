"""Frozen B3 diagnostics. Public tests require neither raw data nor Torch."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.b3_calibration import calibration, ce, mass_stats, ray_factor
from splatgain.b3.contribution import RAW_DENOMINATOR, SCALE


class CalibrationChecks(unittest.TestCase):
    def test_three_categories_and_zero_exposure(self):
        a, b = np.log(2.), np.log(3.)
        y = np.array([.1, .3, 0.])
        s = ce(y[0], y[1], a, b)
        expected = -np.dot([.1, .3, .6], np.log([.5, 1./6., 1./3.]))
        self.assertAlmostEqual(s["total"], expected)
        self.assertEqual(ce(y[2], y[2], a, 1000.)["direction"], 0.)
        self.assertIsNone(mass_stats(y[2:], y[2:], .5)["relative_bias"])

    def test_source_mean_only(self):
        src = dict(pos=np.array([.4, .2]), neg=np.array([.1, .1]))
        dst = dict(pos=np.array([.1]), neg=np.array([.5]))
        # Constant predicts 0.3 positive and 0.1 negative, even under shift.
        x = calibration(src, dst, np.log([.4/.6]), np.log([3.]))
        self.assertAlmostEqual(x["relative_ce"], 0.)
        self.assertAlmostEqual(x["positive"]["relative_bias"], 2.)
        self.assertAlmostEqual(x["negative"]["relative_bias"], -.8)
        with self.assertRaises(ValueError):
            calibration(src, dst, np.array([np.inf]), np.array([1.]))

    def test_only_two_modes_invert_to_counts(self):
        event = dict(nref=np.array([10, 100]), query_ids=np.array(["a", "b"]))
        self.assertAlmostEqual(ray_factor("raw", event)*SCALE, RAW_DENOMINATOR)
        self.assertAlmostEqual(ray_factor("pooled", event)*SCALE, 110.)
        for k in ("views", "grouped", "risk"):
            with self.assertRaises(ValueError):
                ray_factor(k, event)
        event["query_ids"][1] = "a"
        with self.assertRaises(ValueError):
            ray_factor("pooled", event)

    def test_released_diagnostics(self):
        data = json.loads((ROOT/"results/b3/calibration.json").read_text(encoding="utf8"))
        b2 = json.loads((ROOT/"results/b2/prediction_check.json").read_text(encoding="utf8"))
        for scene, obj in data["scenes"].items():
            self.assertNotEqual(scene, obj["source"])
            self.assertEqual(set(obj["modes"]), {"raw","pooled","views","grouped","risk"})
            for mode, row in obj["modes"].items():
                for field in ("truth_sum", "predicted_sum"):
                    self.assertAlmostEqual(row["exposure"][field],
                                           row["positive"][field] + row["negative"][field])
                self.assertAlmostEqual(row["model_ce"]["total"] - row["source_constant_ce"]["total"],
                                       row["difference_ce"]["total"])
                self.assertEqual(mode in ("raw","pooled"), "count_check" in row)
                for key, result in row.get("count_check", {}).items():
                    self.assertEqual(result["b2_mae"], b2[scene][key]["mae"])
                    self.assertEqual(result["n"] * 48, obj["candidates"])
