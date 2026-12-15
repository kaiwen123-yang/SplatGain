"""Read-only checks of the forced B2 control and its comparators."""
import sys
import unittest
import numpy as np

from experiments.s1_gate import (FORCE, GATE, METHODS, RISK, ROOT, SIMPLE, UNARY,
                                 changes, load, policies)


class GateTests(unittest.TestCase):
    def test_eligible_swap_and_refill(self):
        base = list(range(36)) + [49, 50]
        other = list(range(1, 37)) + [49, 50]
        self.assertEqual(changes(base, other), 1)
        for invalid in (other[:-1], other[:-1] + [51], [2] + other[1:]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                changes(base, invalid)

    @unittest.skipUnless(sys.platform.startswith("linux"), "B2 policies initialize the Linux CPU rasterizer")
    def test_only_selection_disables_pair(self):
        p = policies("vista_b3")
        self.assertTrue(p[GATE].route)
        self.assertFalse(p[FORCE].route)
        self.assertFalse(p[UNARY].route)
        self.assertEqual(p[UNARY].variant, "unary")
        self.assertEqual(p[UNARY].mode, "interaction")
        for key, val in p[FORCE].params.items():
            np.testing.assert_array_equal(val, p[UNARY].params[key])

    def test_matched_next_query_and_receipts(self):
        scores = load(ROOT / "results/s1/gate.json")["clips"]
        earlier = load(ROOT / "results/s1/scale_replay.json")["clips"]
        self.assertEqual(set(scores), set(earlier))
        for scene, records in scores.items():
            ids = earlier[scene]["queries"]
            self.assertEqual(records["prefix"][-1], records["final"][-1])
            for key in ("fork_simple", "fork_b1"):
                items = records[key]["events"]
                self.assertEqual(len(items), len(ids) * 3 - 1)
                self.assertEqual(sum(r["immediately_before_query"] for r in items), len(ids))
                self.assertFalse(any(r["gate_called"] for r in items))
                self.assertFalse(any(r["swaps_vs_simple"][GATE] for r in items))
            for rows in (records["fork_simple"]["views"], records["fork_b1"]["views"],
                         records["prefix"], records["final"]):
                self.assertEqual([r["query"] for r in rows], ids)
                for row in rows:
                    for cm in ("10", "5"):
                        for reg in ("full", "object", "edge"):
                            v = row[cm][reg]
                            for k in (*METHODS, "force_vs_unary"):
                                i, j = (FORCE, UNARY) if k == "force_vs_unary" else (k, SIMPLE)
                                a, b = v[i]["states"], v[j]["states"]
                                self.assertEqual(sum(a), sum(b))
                                self.assertEqual(v[k]["near_change"], a[0] - b[0])
                                self.assertEqual(v[k]["net"], a[1] - b[1])
                                self.assertEqual(v[k]["net"], v[k]["gain"] - v[k]["harm"])
                            self.assertEqual(sum(v[RISK]["states"]), sum(v[SIMPLE]["states"]))
