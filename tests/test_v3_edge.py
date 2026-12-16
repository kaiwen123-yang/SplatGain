import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import v3_edge as edge


class Inference(unittest.TestCase):
    def test_requires_opt_in(self):
        with patch.object(edge, "isolated") as gpu, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                edge.main(["--output", "unrequested.csv"])
            gpu.assert_not_called()

    def test_smoke(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/"timing.csv"
            args = ["--cpu-smoke", "--output", str(out), "--warmup", "2", "--repeats", "3"]
            with patch.object(edge, "isolated") as gpu:
                self.assertEqual(edge.main(args), 0)
                gpu.assert_not_called()
            with out.open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual((row["status"], row["backend"], row["completed"]), ("ok", "numpy_smoke", "3"))
            self.assertGreater(float(row["p50_ms"]), 0)
            self.assertGreaterEqual(float(row["p95_ms"]), float(row["p50_ms"]))
            self.assertGreaterEqual(float(row["p99_ms"]), float(row["p95_ms"]))
            self.assertFalse(row["peak_allocated_bytes"])
            with self.assertRaises(FileExistsError):
                edge.main(args)

    def test_synchronization_and_warmup_exclusion(self):
        events = []
        row = edge.config(6, 1024, False, 1, 2)
        with patch.object(edge, "perf_counter_ns", side_effect=[0, 90_000_000, 0, 1_000_000, 0, 3_000_000]):
            edge.measure(row, lambda: events.append("forward"), lambda: events.append("sync"), lambda y: True)
        self.assertEqual(events, ["sync", "forward", "sync"]*3)
        self.assertEqual((row["first_ms"], row["p50_ms"], row["p95_ms"]), (90., 2., 2.9))
        self.assertAlmostEqual(row["p99_ms"], 2.98)

    def test_expanded_matrix(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)/"matrix.csv"
            with patch.object(edge, "isolated", side_effect=lambda r: dict(r, status="ok")):
                edge.main(["--run-cuda", "--tokens", "2048", "8192", "--dtype", "float32",
                           "--output", str(out)])
            with out.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(r["dtype"] == "float32" for r in rows))
            self.assertEqual([r["layers"] for r in rows[::2]], ["6", "12", "24"])

    def test_failure_status(self):
        for error, status in [(MemoryError(), "oom"), (RuntimeError("CUDA out of memory"), "oom"),
                              (RuntimeError(), "failed"), (ImportError(), "missing_dependency")]:
            def fail(row):
                raise error
            row = edge.execute(edge.config(24, 4096, False, 1, 2), fail)
            self.assertEqual(row["status"], status)
            self.assertEqual((row["p50_ms"], row["p95_ms"]), ("", ""))
