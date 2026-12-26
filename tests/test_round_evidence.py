"""Rejection and arithmetic tests for public per-view data. No hardware required."""
import csv
from io import StringIO
import unittest
from experiments.round_evidence import ETH_HEADER,HEADER,validate
from experiments.round_review import recompute


def sample(indices,eth=False):
    cols = ETH_HEADER if eth else HEADER
    out = StringIO()
    w = csv.DictWriter(out,fieldnames=cols,lineterminator="\n")
    w.writeheader()
    for i in indices:
        row = dict.fromkeys(cols,0)
        n = 100 if i==indices[0] else 200
        row.update(index=i,valid=n,near=n,hit=n-20,miss=20,near_hit=n-20,
                   ok10=n-20,ok20=n-20,ok50=n-20,ok100=n-20,near_ok10=n-20,
                   sse=500 if n==100 else 200,abs_m=5,channels=739*458*3 if eth else 640*480*3,
                   ssim=.91,lpips=.1)
        w.writerow(row)
    return out.getvalue().encode("ascii")


class Evidence(unittest.TestCase):
    def test_no_repeated_and_no_write_rows(self):
        for ids in ((39,39),(8,79),(79,39)):
            with self.assertRaises(ValueError):
                validate(sample(ids),False)

    def test_eth_columns_and_clock(self):
        p = sample([4,12],True)
        self.assertEqual(validate(p,True),2)
        q,mask = recompute(p,"plant_3")
        self.assertEqual(len(mask),2)
        self.assertAlmostEqual(q["ok10_pct"],100*260/300)
        self.assertAlmostEqual(q["mae_cm"],100*10/260)
        self.assertIsNone(q["edge10_pct"])
        with self.assertRaises(ValueError):
            validate(p,False)

    def test_reject_extra_columns_or_nonfinite_numbers(self):
        p = sample([4,12],True)
        for data in (p.replace(b"index,",b"index,actor,"),p.replace(b"0.91",b"NaN"),p.replace(b"0.91",b"unexpected")):
            with self.assertRaises(ValueError):
                validate(data,True)

    def test_bad_published_denominator(self):
        p = sample([4,12],True).replace(b"4,100,80",b"4,102,80")
        with self.assertRaises(ValueError):
            recompute(p,"plant_3")
