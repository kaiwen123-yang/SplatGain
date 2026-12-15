"""No real sequences or policy weights are read by these tests."""
import contextlib
import io
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from experiments import b2_timing as timing


def _observation(name):
    return dict(variant=name, sequence_sha256="scene", input_sha256="frames",
                map_ids=["f1", "f2"], query_ids=["q1", "q2"],
                points=10, final_sha256="map-" + name, update_ms=[4., 8.], read_ms=[1., 1.],
                **{k: 1.0 if name == "b1" else 0.9 for k in timing.GATES + timing.AUX})


class CostTests(unittest.TestCase):
    def test_quantiles(self):
        for df, expected in [(1, 6.313752), (2, 2.919986), (5, 2.015048), (20, 1.724718)]:
            self.assertAlmostEqual(timing._t95(df), expected, places=5)
        self.assertEqual(timing._p95([3, 1, 2]), 3)
        self.assertEqual(timing._p95(list(range(1, 21))), 19)
        self.assertEqual(timing._median_upper(range(4)), (None, None))
        self.assertEqual(timing._median_upper(range(1, 7)), (6, 63/64))

    def test_bounds_and_order(self):
        pairs = [{"A": {"v": 2}, "B": {"v": x}, "order": "AB" if x == 1 else "BA"}
                 for x in [1, 4] * 3]
        row = timing.summarize(pairs, "v")
        self.assertAlmostEqual(row["ratio_geomean"], 1.0)
        self.assertEqual(row["ratio_of_totals"], 1.25)
        self.assertEqual(row["by_order_geomean"], {"AB": 0.5, "BA": 2.0})
        self.assertFalse(row["nonincrease_both"])
        self.assertGreater(row["u95_geomean_t"], 1.)
        self.assertIsNone(timing.summarize(pairs[:4], "v")["nonincrease_both"])
        for bad in [math.nan, 0., -1., math.inf]:
            pairs[0]["B"]["v"] = bad
            with self.assertRaises(ValueError):
                timing.summarize(pairs, "v")

    def test_reproducibility_guards(self):
        for key in ("input_sha256", "query_ids", "map_ids", "final_sha256", "points"):
            pairs = [{"A": _observation("a"), "B": _observation("b")} for _ in range(2)]
            timing._check(pairs)
            pairs[1]["B"][key] = "changed"
            with self.assertRaises(ValueError):
                timing._check(pairs)

    def test_balanced_fresh_workers(self):
        calls = []

        def fake(command, env):
            self.assertEqual(env["OPENBLAS_NUM_THREADS"], "1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            arm = command[command.index("--worker") + 2]
            calls.append(arm)
            return _observation(arm)

        args = SimpleNamespace(root=Path("synthetic"), models=Path("no-models"),
                               pairs=6, baseline="b1", variant="interaction")
        with patch.object(timing, "_run", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            report = timing.audit_scene(args, "test")
        self.assertEqual(calls, ["b1", "interaction", "interaction", "b1"] * 3)
        self.assertTrue(report["all_four_nonincrease"])
        self.assertAlmostEqual(report["metrics"]["wall_s"]["u95_geomean_t"], 0.9)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux wait4 required")
    def test_process_accounting_without_model(self):
        command = [sys.executable, "-c", f"print('{timing.MARKER}' + '{{}}')"]
        obs = timing._run(command, timing._child_env())
        for name in ("wall_s", "cpu_s", "peak_rss_kib"):
            self.assertGreater(obs[name], 0)


if __name__ == "__main__":
    unittest.main()
