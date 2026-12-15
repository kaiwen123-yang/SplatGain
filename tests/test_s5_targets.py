from pathlib import Path
import json
import unittest
import numpy as np

from splatgain.consensus import combine,consensus
from splatgain.real.sequence import Frame
from experiments.s5_targets import lift


class Targets(unittest.TestCase):
    def test_common_depth_without_target(self):
        z = np.array([[[1.,2.,0]],[[1.01,0,0]],[[2.,3.,1.]],[[2.01,0,1.]]])
        depth,n = combine(z)
        np.testing.assert_allclose(depth,[[1.005,0,1.]])
        np.testing.assert_array_equal(n,[[2,0,2]])
        frames = [Frame(str(i),i,np.eye(3),np.eye(4),np.zeros((2,2,3)),
                       np.full((2,2),6. if i==2 else 1.)) for i in range(5)]
        got,count = consensus(frames,frames[2])
        np.testing.assert_array_equal(got,np.ones((2,2)))
        np.testing.assert_array_equal(count,np.full((2,2),4))

    def test_lift_never_touches_future_births(self):
        got = lift(np.array([3,-1,4]),dict(ids=np.arange(3)),dict(ids=np.arange(6)))
        self.assertEqual(got.tolist(),[3,-1,4,-1,-1,-1])
        with self.assertRaises(ValueError):
            lift(np.array([0,1]),dict(ids=np.arange(2)),dict(ids=np.array([1,0,2])))

    def test_matched_early_labels(self):
        root = Path(__file__).resolve().parents[1]/"results"
        old,new = (json.loads((root/f"{k}/targets.json").read_bytes())["clips"] for k in ("s4","s5"))
        self.assertEqual(sum(r["interventions"] for r in new.values()),5316)
        for n,v in new.items():
            for k in ("raw","joint"):
                a = sum(np.asarray(old[n][k][str(h)]["by_action"]) for h in (1,3))/2
                np.testing.assert_allclose(v[k]["arrival"],a[:,:3].sum(1)-a[:,3:].sum(1),atol=1.e-6)
                self.assertEqual(np.sum(v[k]["sign"]),48*6*old[n][k]["1"]["prefixes"])
