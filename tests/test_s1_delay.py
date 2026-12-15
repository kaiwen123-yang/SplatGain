"""Verify recorded three-write comparisons without local image dependencies."""
import unittest
import numpy as np

from experiments.s1_delay import FORCE, SIMPLE, ROOT, load, score
from splatgain.real.sequence import Frame


class DelayTests(unittest.TestCase):
    def test_reversal_cancels_net_only(self):
        q = Frame("x", 0., np.eye(3), np.eye(4), np.zeros((1, 3, 3)), np.array([[1., 1., 0.]]))
        z = np.array([[1., np.inf, np.inf]])
        w = np.array([[.5, 1., np.inf]])
        e = score(dict(base=z, fixed=w, replan=z, force=z), q, 10)
        self.assertEqual((e["direct"]["gain"], e["direct"]["harm"]), (1, 1))
        self.assertEqual(e["direct"]["near_change"], 1)
        self.assertEqual(e["reselection"]["near_change"], -1)
        self.assertEqual(e["total"]["gain"], 0)

    def test_matched_queries_support_and_telescope(self):
        gate = load(ROOT / "results/s1/gate.json")["clips"]
        data = load(ROOT / "results/s1/delay.json")["clips"]
        self.assertEqual(set(gate), set(data))
        for name, rows in data.items():
            ref = gate[name]["prefix"]
            self.assertEqual([r["query"] for r in rows], [q["query"] for q in ref])
            self.assertEqual([r["next_query"] for r in rows[:-1]], [q["query"] for q in ref[1:]])
            self.assertNotIn("new", rows[-1])
            for j, r in enumerate(rows):
                for cm in ("10", "5"):
                    fork = gate[name]["fork_simple"]["views"][j]
                    self.assertEqual(r["immediate"][cm], fork[cm]["full"][FORCE])
                    if j == len(rows) - 1:
                        continue
                    self.assertEqual(len(r["follow"]), 3)
                    for key in ("old", "new"):
                        e = r[key][cm]
                        for field in ("net", "near_change"):
                            self.assertEqual(sum(e[t][field] for t in ("direct", "reselection", "repeat")),
                                             e["total"][field])
                        for item in e.values():
                            self.assertEqual(item["net"], item["gain"] - item["harm"])
                        self.assertEqual(e["repeat"]["states"], e["total"]["states"])
                        if key == "new":
                            b = ref[j+1][cm]["full"][SIMPLE]["states"]
                            x = e["total"]
                            self.assertEqual(sum(b), sum(x["states"]))
                            self.assertEqual(x["net"], x["states"][1] - b[1])
                            self.assertEqual(x["near_change"], x["states"][0] - b[0])
