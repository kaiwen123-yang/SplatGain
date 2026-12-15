from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"results/s4"


class Audit(unittest.TestCase):
    def test_common_support_and_unobserved_counts(self):
        for n in ("bonn","vista","vista_new","vista_b3"):
            doc = json.loads((ROOT/f"audit/{n}.json").read_bytes())
            self.assertEqual(len(doc["arms"]),11)
            for folder,expected in doc["source"].items():
                self.assertEqual(sha256((ROOT/f"{folder}/{n}.json").read_bytes()).hexdigest(),expected)
            for k,r in doc["arms"].items():
                for domain in ("scan","sensor"):
                    np.testing.assert_array_equal(r[domain],np.add(r[domain+"_common"],r[domain+"_only"]))
                    self.assertEqual(r[domain][3],r[domain][1]-r[domain][2])
                signs = sum(np.asarray(r[t]) for t in ("similar","closer","farther"))
                self.assertEqual(signs.sum(),r["scan_common"][0])
                self.assertEqual(signs.sum(),r["sensor_common"][0])
                if n=="bonn" and k=="periodic_time_11":
                    self.assertEqual(r["scan"][1:4],[0,0,0])
