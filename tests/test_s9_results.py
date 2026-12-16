"""Receipt regression independent of private images or the native renderer."""
import unittest
from experiments import s9_report as R
from experiments.s9_components import contributions
from experiments.s9_anchor import audit

D = R.ROOT/"results/s9"


class ReviewTests(unittest.TestCase):
    def test_permutations(self):
        n = 0
        for room in R.ROOMS:
            table = R.read(D/f"components_{room}.csv")
            self.assertEqual(len(table),len({(r["query"],r["mask"]) for r in table}))
            for a in R.read(D/f"allocation_{room}.csv"):
                lookup = {int(r["mask"]):int(r[a["metric"]]) for r in table if r["query"]==a["query"]}
                self.assertEqual(lookup[15]-lookup[0],int(a["net"]))
                for name, target in zip(("camera","normal","scale","birth"),contributions(lookup)):
                    self.assertAlmostEqual(float(a[name]),target,places=5)
            n += len(table)
        self.assertEqual(n,608)

    def test_playback(self):
        records = R.read(D/"screen.csv")
        self.assertEqual(len(records),114)
        for r in records:
            delta = sum(int(r[k]) for k in ("top","middle","bottom"))
            self.assertEqual(delta,int(r["total"]))
            self.assertEqual(delta,int(r["repaired"])-int(r["damaged"]))

    def test_trajectories(self):
        rows,total,same = R.collect(D)
        self.assertEqual([len(rows),total],[434,228])
        self.assertEqual(R.read(D/"summary.csv"),[{k:str(v) for k,v in r.items()} for r in rows])
        diffs = list(R.reproduction(D))
        self.assertEqual(len(diffs),456)
        self.assertEqual(same,sum(r["same_state"] for r in diffs if r["clock"]=="arrival"))
        self.assertTrue(all(r["same_state"] for r in diffs if r["arm"]=="standard"))
        self.assertEqual(len(audit(D)),160)
