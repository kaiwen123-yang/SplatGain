import json
from pathlib import Path
import unittest
import numpy as np

from experiments.s4_targets import status,transitions


class Targets(unittest.TestCase):
    def test_six_events_and_wrong_to_wrong(self):
        a = np.array([1,2,3,0,0,0,1,3,0])
        b = np.array([0,0,0,1,2,3,3,2,0])
        y = transitions(a,b,np.arange(len(a))/10.)
        np.testing.assert_array_equal(y[0],np.ones(6))
        np.testing.assert_allclose(y[1],np.arange(6)/10.)
        np.testing.assert_array_equal(status(np.array([.8,1.,1.2,0.]),np.ones(4)),[1,0,2,3])

    def test_support_conservation_and_matched_horizons(self):
        root = Path(__file__).resolve().parents[1]/"results"
        d = json.loads((root/"s4/targets.json").read_bytes())["clips"]
        prev = json.loads((root/"s3/isolated.json").read_bytes())["clips"]
        self.assertEqual(sum(v["interventions"] for v in d.values()),4749)
        for n,r in d.items():
            for weighting in ("raw","joint"):
                y = r[weighting]
                a = sum(np.array(y[h]["by_action"]) for h in ("1","3"))
                net = a[:,:3].sum(1)-a[:,3:].sum(1)
                np.testing.assert_allclose(net,prev[n]["future"][weighting]["isolated"],atol=1.e-6)
                for h in ("6","9"):
                    self.assertEqual(np.sum(y["short_vs_"+h]["sign"]),y[h]["prefixes"]*48*6)
                for h in ("1","3","6","9"):
                    # Widening cannot move the threshold deeper or turn a hit into a miss.
                    self.assertEqual(np.sum(np.array(y[h]["by_action"])[-1,[0,4,5]]),0)
