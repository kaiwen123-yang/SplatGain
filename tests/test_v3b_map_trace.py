"""Check local row reconstruction and the seven-scene numeric ledger."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.v3b_map_trace import archive, replay
from splatgain.real.sequence import digest


class Trace(unittest.TestCase):
    def test_unrecorded_ray_and_replay(self):
        data = np.array([[1., 1., .06, 1., 0., 1., .3, 1., 0., 0.],
                         [2., 1., .12, 1., 0., 1., .7, 0., 0., 1.]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"proof.npz"
            item, = archive(path, data, np.array([23, 42]), (4, 4), [(1, 1)])
            self.assertEqual(item["witness_sha"], digest(*replay(path, 1, 1).values()))
            other = replay(path, 2, 1)
            self.assertEqual(other["id"].tolist(), [23, 42])
            self.assertAlmostEqual(other["before"][1], 1-.3*np.exp(-.5))
            with self.assertRaises(ValueError):
                replay(path, 4, 1)

    def test_views_and_conservation(self):
        root = ROOT/"results"/"v3b"/"map"
        with (root/"rays.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with (root/"unscored.csv").open(encoding="utf-8") as f:
            lost = list(csv.DictReader(f))
        self.assertEqual((len(rows), len(lost)), (287*2*2*5, 18))
        tags = set()
        for r in rows:
            self.assertLess(float(r["balance"]), 1.e-10)
            self.assertEqual(float(r["alpha30"]) >= .5, bool(r["first_z"]))
            self.assertEqual(len(r["witness_sha"]), 64)
            tags.add((r["scene"], r["index"], r["map"], r["renderer"], r["probe"]))
        self.assertEqual(len(tags), len(rows))


if __name__ == "__main__":
    unittest.main()
