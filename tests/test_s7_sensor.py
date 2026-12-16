import csv
from pathlib import Path
import unittest

import numpy as np

from experiments.s7_sensor import counts, delta, motion, shifts, split, unpack
from splatgain.geometry import so3_exp


class SensorAudit(unittest.TestCase):
    def test_causal_motion_sign_and_startup(self):
        T = np.eye(4)
        T[:3, 3] = [0., 0., .05]
        T[:3, :3] = so3_exp([.02, 0., 0.])
        pair = [(1., np.eye(4)), (1.1, T)]
        np.testing.assert_array_equal(motion(pair[:1], 1.2, .01), np.eye(4))
        for direction in (-1, 1):
            step = motion(pair, 1.2, direction * .01)
            np.testing.assert_allclose(step[:3, :3], so3_exp([direction * .002, 0., 0.]))
            np.testing.assert_allclose(step[:3, 3], [0., 0., direction * .005])
        with self.assertRaises(ValueError):
            motion(pair, 1.1, .01)
        with self.assertRaises(ValueError):
            motion(pair[::-1], 1.2, .01)

    def test_common_shift_never_wraps_or_changes_support(self):
        raw = np.arange(49).reshape(7, 7) * .01 + 1
        raw[2, 2] = 0
        good, variants = shifts(raw)
        self.assertEqual(good.sum(), 25 - 5)
        self.assertFalse(good[[0, -1], :].any() or good[:, [0, -1]].any())
        self.assertEqual(variants["x+"][3, 3], raw[3, 4])
        self.assertEqual(variants["y-"][3, 3], raw[2, 3])
        for value in variants.values():
            self.assertTrue((value[good] > 0).all())

    def test_depth_regions_partition_and_exclusions(self):
        ref = np.ones((10, 10))
        ref[5:] = 2.
        raw = ref.copy()
        raw[0, :6] = [0., 9., 1.04, 1.06, .70, 1.2]
        ref[9, 9] = 0
        good, zones = split(ref, raw)
        np.testing.assert_array_equal(sum(z.astype(int) for z in zones.values()), good)
        self.assertEqual(good.sum(), 97)
        self.assertTrue(zones["edge_le5"][5, 5])
        for i, k in enumerate(("le5", "5to10", "near10", "far10"), 2):
            self.assertTrue(zones["other_" + k][0, i])

    def test_strict_reversals_and_single_sided_changes_are_distinct(self):
        before = np.array([2., 1., np.inf, 2., 10.])
        after = np.array([1., 2., 1., np.inf, 1.])
        ref = delta(before, after, np.ones(5))
        sensor = delta(before, after, np.array([2., 2., 3., 2., 1.]))
        shared = np.array([True, True, True, True, False])
        v = unpack(counts(ref, sensor, shared))
        self.assertEqual((v["rays"], v["ref"], v["sensor"]), (4, 1, -1))
        for key in ("ref_harm_sensor_gain", "ref_gain_sensor_harm", "sensor_harm_only", "ref_gain_only"):
            self.assertEqual(v[key], 1)

    def test_archived_sensor_denominators_and_independent_packet_rebuild(self):
        folder = Path(__file__).resolve().parents[1] / "results/s7"

        def read(stem):
            with (folder / f"sensor_{stem}.csv").open(encoding="utf8", newline="") as f:
                return list(csv.DictReader(f))

        views = read("views")
        self.assertEqual(len(views), 38 * 2 * 3)
        for row in views:
            if row["room"] == "meeting":
                self.assertEqual(row["sensor"], "")
                continue
            self.assertEqual(int(row["rays"]) + int(row["no_sensor_rays"]), int(row["valid"]))
            self.assertEqual(int(row["ref"]) + int(row["no_sensor_net"]), int(row["net10"]))
        controls = {(r["alignment"], r["clock"]): r for r in read("bonn")}
        for mode in ("identity", "previous"):
            rows = read("live_" + mode)
            self.assertEqual(len(rows), 20)
            self.assertEqual(len({r["packets"] for r in rows}), 1)
            for r in rows:
                base = controls[mode, r["clock"]]
                self.assertEqual(r["valid"], base["valid"])
                self.assertEqual(r["points"], base["final_points"])
                for cm in ("10", "5"):
                    self.assertEqual(int(r["correct" + cm]) - int(base["correct" + cm]),
                                     int(r["net" + cm]))
                self.assertEqual(int(r["ref_common"]) + int(r["ref_missing"]), int(r["net10"]))


if __name__ == "__main__":
    unittest.main()
