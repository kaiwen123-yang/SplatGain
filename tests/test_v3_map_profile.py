"""Published renderer and completion-timestamp consistency, independent of CUDA."""
import csv
from pathlib import Path
import unittest


def ledger(name):
    path = Path(__file__).resolve().parents[1]/"results"/"v3"/"opt"/f"profile_{name}.csv"
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Profile(unittest.TestCase):
    def test_renderer_pairs(self):
        pairs = {}
        for r in ledger("renderer"):
            key = r["points"], r["mode"], r["trial"]
            pairs.setdefault(key, []).append(r)
        self.assertEqual(len(pairs), 60)
        for pair in pairs.values():
            self.assertEqual({r["backend"] for r in pair}, {"native_fp64_host", "gsplat_fp32_resident"})
            self.assertTrue(all(float(r["wall_ms"]) > 0 and int(r["bytes"]) > 0 for r in pair))
            self.assertEqual(pair[0]["rgb_mae"], pair[1]["rgb_mae"])
            self.assertEqual(pair[0]["mode"] == "forward_vjp", bool(pair[0]["rgb_grad_relative_l2"]))

    def test_time_to_quality(self):
        rows = ledger("deadline")
        self.assertEqual(len(rows), 14)
        all_scores = ledger("timed_summary")
        scores = {r["branch"]: r for r in all_scores}
        for r in rows:
            self.assertLessEqual(float(r["actual_ms"]), float(r["budget_ms"]))
            self.assertLessEqual(float(r["actual_ms"]), float(r["complete_ms"]))
            self.assertEqual(r["exclusive"], "0")
            matching = scores[r["branch"] if int(r["step"]) else "D0_k0"]
            self.assertEqual(matching["rays"], scores["D0_k0"]["rays"])
            self.assertEqual(matching["scored"], "14")


if __name__ == "__main__":
    unittest.main()
