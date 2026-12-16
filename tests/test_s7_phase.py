import csv
from pathlib import Path
import unittest

import numpy as np

from experiments.s7_phase import phases, describe, groups, transition


class PhaseAudit(unittest.TestCase):
    def test_offset_and_complete_sum(self):
        a = np.arange(128).reshape(8,16)-71
        v = phases(a)
        self.assertEqual(v[5], a[1::4,1::4].sum())
        self.assertEqual(v.sum(), a.sum())
        with self.assertRaises(ValueError):
            phases(a[:-1])

    def test_zero_net_is_not_zero_interaction(self):
        d = transition(np.array([0.,1.,0.,1.]), np.array([1.,0.,1.,0.]),
                       np.array([1.,1.,0.,np.inf]))
        np.testing.assert_array_equal(d, [1,-1,0,0])
        audit = describe(d, np.zeros_like(d))
        self.assertEqual(audit["interaction"], 0)
        self.assertEqual(audit["residual_l1"], 2)

    def test_empty_and_malformed_selections(self):
        empty = dict(sites={"full":[], "fixed":[], "fixed_random":[]})
        self.assertFalse(any(mask.any() for _,mask in groups(empty, [], np.zeros(48,bool))))
        with self.assertRaises(ValueError):
            list(groups(empty, [], np.ones(48,bool)))

    def test_receipts(self):
        folder = Path(__file__).resolve().parents[1]/"results/s7"
        def load(name):
            with (folder/f"phase_{name}.csv").open(encoding="utf8") as f:
                return list(csv.DictReader(f))
        single, joint = load("single"), load("joint")
        self.assertEqual(len(joint), 32*3*2*2*4)
        for r in single + joint:
            self.assertEqual(sum(int(r[f"p{i}"]) for i in range(16)), int(r["net10"]))
            self.assertEqual(int(r["repair"])-int(r["harm"]),int(r["net10"]))
        for clock, before in (("arrival",(971,205,-46)), ("final",(661,73,-79))):
            x = [r for r in single if r["clock"]==clock and r["model"]=="attention"]
            p = np.array([int(r["p5"]) for r in x])
            self.assertEqual((len(x), np.count_nonzero(p), p.sum()),before)
        for r in joint:
            self.assertEqual(int(r["additive"])+int(r["interaction"]),int(r["net10"]))
            self.assertLessEqual(abs(int(r["interaction"])),int(r["residual_l1"]))
