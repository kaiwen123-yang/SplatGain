"""Independent sensor consistency, missing-data accounting and held-out receipts."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
OUT = ROOT / "results/s1"
try:
    from experiments.s1_metric_imu import inertial_pairs, solve, orientations
    from experiments.s1_metric import scale_gate, GRID, METRICS
    from experiments.s1_metric_data import INDEX
except ImportError as exc:
    if exc.name not in ("cv2", "PIL"):
        raise
    INDEX = None


@unittest.skipIf(INDEX is None, "Optional real-data dependencies missing")
class SensorTests(unittest.TestCase):
    def test_known_motion_on_irregular_timestamps(self):
        t = np.arange(0., 4., .07)
        t[1::2] += .009
        pose = np.column_stack([np.sin(t), np.cos(2*t), t**2])
        q = np.tile([0., 0., 0., 1.], (len(t), 1))
        q[1::2] *= -1.
        u = np.arange(-.1, 4.1, .002)
        a = .31 * np.column_stack([-np.sin(u), -4*np.cos(2*u), 2*np.ones(len(u))])
        imu = np.column_stack([u, a + [0., -9.81, 0.]])
        rows = inertial_pairs(t, pose, q, imu, 4, 0.)
        result = solve(rows)
        self.assertAlmostEqual(result["fitted"], .31, places=5)
        self.assertAlmostEqual(solve(rows, False)["gravity_norm"], 9.81, places=5)
        np.testing.assert_allclose(orientations(t, q, u), np.tile(np.eye(3), (len(u), 1, 1)))

    def test_no_scale_without_excitation(self):
        with self.assertRaises(ValueError):
            solve((np.zeros((20, 3)), np.ones((20, 3)), np.zeros((20, 3, 3)), np.zeros((20, 3, 3))))

    def test_missing_pair_is_not_a_win(self):
        rows = [dict(n=1, **{key: np.abs(GRID - .256).tolist() for key in METRICS}) for _ in range(9)]
        for row in rows[-3:]:
            row["rgb_mae_255"] = None
        metrics, passed = scale_gate(rows)
        self.assertFalse(passed)
        self.assertEqual(metrics["rgb_mae_255"]["wins"], 6)
        rows[-3]["rgb_mae_255"] = rows[0]["rgb_mae_255"]
        self.assertTrue(scale_gate(rows)[1])


class PublishedChecks(unittest.TestCase):
    def test_room_selection_and_new_receipts(self):
        candidates = json.loads((OUT / "metric_room_index.json").read_bytes())
        self.assertEqual(sum(c["accepted"] for c in candidates), 1)
        self.assertTrue(candidates[-1]["accepted"])
        self.assertEqual(candidates[-1]["count"], 54)
        self.assertLessEqual(candidates[-1]["bytes"], 15_000_000)
        data = (OUT / "metric_room_map.json").read_bytes()
        before = json.loads(data)
        after = json.loads((OUT / "metric_room_held.json").read_bytes())
        self.assertEqual(after["map_sha256"], sha256(data).hexdigest())
        self.assertEqual(after["input"]["index_sha256"], candidates[-1]["subset_hash"])
        self.assertEqual(before["input"]["image_count"], 36)
        self.assertFalse(after["input"]["missing"])
        self.assertEqual(len(before["records"]), 9)
        checks = [m["wins"] >= 7 and .224 <= m["best"] <= .288 for m in before["pooled"].values()]
        self.assertEqual(before["passed"], all(checks))
        for track in after["tracks"].values():
            self.assertEqual(len(track["events"]), 6)
            self.assertEqual(track["valid"], sum(e["valid"] for e in track["events"]))
            self.assertTrue(all(e["quota"] <= 256 for e in track["events"] if e["status"] == "scored"))
            self.assertEqual(track["passed"], sum(track["differences"]) > 0 and
                             sum(v > 0 for v in track["differences"][1:]) >= 4)

    def test_two_stage_binding(self):
        payload = (OUT / "metric_map.json").read_bytes()
        record = json.loads(payload)
        held = json.loads((OUT / "metric_held.json").read_bytes())
        self.assertEqual(held["map_sha256"], sha256(payload).hexdigest())
        self.assertEqual(held["input"]["sequence_sha256"], record["input"]["sequence_sha256"])
        self.assertEqual((record["input"]["image_count"], held["input"]["image_count"]), (33, 50))
        self.assertEqual([d["status"] for d in record["decisions"]].count("rgb_missing"), 3)
        self.assertEqual(sum(r["rgb_mae_255"] is not None for r in record["records"]), 6)
        self.assertEqual(len(record["records"]), 9)
        self.assertFalse(record["passed"])

    def test_reconstruct_decisions(self):
        held = json.loads((OUT / "metric_held.json").read_bytes())
        for mode, track in held["tracks"].items():
            self.assertEqual(len(track["events"]), 6)
            self.assertEqual(sum(e["valid"] for e in track["events"]), track["valid"])
            diffs = []
            for e in track["events"]:
                self.assertEqual(e["quota"], 256)
                self.assertTrue(all(int(h) < int(e["query"])-1 and int(h) % 4 != 0 for h in e["pool"]))
                if mode == "tracked":
                    self.assertFalse(set(e["pool"]) & {"0013", "0014", "0021"})
                values = np.asarray(e["expectation"])
                np.testing.assert_allclose(values[:, 0], values[:, 1]-values[:, 2], atol=2.e-8)
                diffs.append(values[e["selected"]["coverage"], 0] - values[0, 0])
            self.assertEqual(track["wins"], sum(v > 0 for v in diffs[1:]))
            self.assertEqual(track["passed"], sum(diffs) > 0 and track["wins"] >= 4)
            for arm, pooled in track["pooled"].items():
                for key in ("expectation", "full"):
                    rows = [e[key][e["selected"][arm]] for e in track["events"]]
                    np.testing.assert_allclose(np.sum(rows, axis=0), pooled[key])


if __name__ == "__main__":
    unittest.main()
