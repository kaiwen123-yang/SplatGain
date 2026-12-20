import csv
from pathlib import Path
import unittest
import numpy as np

from splatgain.v3g import shortlist


class ProfileTests(unittest.TestCase):
    def test_exact_coupling_against_dense_solves(self):
        rng = np.random.default_rng(1217)
        n = 17
        A = rng.normal(size=(n,6))
        r, b, c = rng.normal(size=(3,n))
        w = rng.random(n)
        w[1] = 0.
        J = np.column_stack([A,np.diag(c)])
        L = np.diag([2.]*6+[1.]*n)
        def direct(take):
            residual = r-b*take
            x = np.linalg.solve(J.T@(w[:,None]*J)+L, J.T@(w*residual))
            return .5*(w@(residual-J@x)**2+x@L@x), x
        mask = np.zeros(n,bool)
        start, _ = direct(mask)
        for quota in range(9):
            keep, pose, local, gain, one = shortlist(A,r,b,w,c,quota=quota)
            value, x = direct(mask)
            np.testing.assert_array_equal(keep,mask)
            np.testing.assert_allclose(np.r_[pose,local],x,atol=1e-12)
            self.assertAlmostEqual(start-value,gain)
            options = [value-direct(mask|(np.arange(n)==j))[0] if not mask[j] and w[j]>0
                       else -np.inf for j in range(n)]
            if not quota:
                np.testing.assert_allclose(one[w>0],np.array(options)[w>0],atol=1e-12)
            mask[np.argmax(options)] = True

    def test_no_signal_or_invalid_precision(self):
        z = np.zeros(9)
        A = np.zeros((9,6))
        self.assertFalse(shortlist(A,z,z,z,z)[0].any())
        for bad in (-1., np.nan):
            with self.assertRaises(ValueError):
                shortlist(A,z,z,z+bad,z)
        with self.assertRaises(ValueError):
            shortlist(A,z,z,z,z,old=0)

    def test_paired_receipts(self):
        root = Path(__file__).resolve().parents[1]/'results/v3g'
        with (root/'paired.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len({(r['scene'],r['index'],r['ranking'],r['refit'])
                              for r in rows}),288*9)
        with (root/'decisions.csv').open() as f:
            summary = list(csv.DictReader(f))
        self.assertEqual(len(summary),27)
        for record in summary:
            group = [r for r in rows if all(r[k]==record[k] for k in ('scene','ranking','refit'))]
            self.assertEqual(len(group),96)
            for key in ('actions','changed_vs_raw','changed_vs_diag','valid','seen_actions'):
                self.assertEqual(sum(int(r[key]) for r in group),int(record[key]))
            observed = sum(float(r['gain_sum']) for r in group)/int(record['valid'])
            self.assertAlmostEqual(observed,float(record['gain_per_site']))
