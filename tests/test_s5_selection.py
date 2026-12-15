from pathlib import Path
import json
import unittest
import numpy as np

from splatgain.selection import initial,select
from splatgain.surfaces import surfaces
from splatgain.real.sequence import Frame


class Selection(unittest.TestCase):
    def test_exact_size_high_confidence_and_random(self):
        x = np.zeros((48,3,15))
        c = np.arange(48)%3
        scores = np.zeros((48,6,2))
        scores[:,0,0] = np.arange(48)+.2
        actions,gap = initial(scores,c)
        self.assertEqual(actions[0],0)
        self.assertAlmostEqual(gap[1],1.1)
        for key in ("mixed","gap","conflict","random","high"):
            j = select(x,c,gap,key,.25,11,0)
            self.assertEqual(len(j),8)
            self.assertTrue((c[j]>0).all())
            np.testing.assert_array_equal(j,select(x,c,gap,key,.25,11,0))
        self.assertEqual(select(x,c,gap,"high",.25,11,0)[-1],47)
        self.assertFalse(len(select(x,c*0,gap,"mixed",.25,11,0)))

    def test_exact_selective_encoding(self):
        # Two visible layers on one ray and one point with invalid measurement.
        z = np.full((120,160),2.)
        z[0,20] = 0.
        view = Frame("v",0,np.eye(3),np.eye(4),np.zeros((120,160,3)),z)
        field = dict(ids=np.array([4,3,6]),center=np.array([[0.,0.,2.],[0.,0.,1.],[20.,0.,1.]]),
                     orientation=np.repeat(np.eye(3)[None],3,axis=0),
                     log_scale=np.zeros((3,3)),opacity_logit=np.full(3,np.log(4.)))
        g = np.array([-1,0,1])
        all_slots = surfaces(field,g,view,np.arange(48))
        self.assertAlmostEqual(all_slots[0,0,8],.8,places=6)
        self.assertAlmostEqual(all_slots[0,1,8],.16,places=6)
        self.assertAlmostEqual(all_slots[0,1,12],.16*(-np.log(.2)),places=6)
        self.assertEqual(all_slots[1,3,1],1)
        self.assertEqual(all_slots[0,0,15],1)
        np.testing.assert_allclose(surfaces(field,g,view,np.array([1,0])),all_slots[[1,0]],atol=1.e-6)
        self.assertEqual(surfaces(field,g,view,np.array([32])).sum(),0)
        with self.assertRaises(ValueError):
            surfaces(field,g,view,np.array([0,0]))

    def test_saved_budget_equality(self):
        root = Path(__file__).resolve().parents[1]/"results"
        choices = json.loads((root/"s5/select.json").read_bytes())["clips"]
        total = 0
        for n,r in choices.items():
            baseline = json.loads((root/f"s4/direct/{n}.json").read_bytes())["arms"]
            for s,item in r.items():
                self.assertNotIn(n,item["train"])
                self.assertEqual(item["weights"],baseline[f"local_{s}"]["weights"])
                for v in item.get("events",[]):
                    masks = v["groups"]
                    size = int(np.ceil(len(masks["full"])*.25))
                    total += size
                    for k in ("mixed","conflict","random","high","gap"):
                        self.assertEqual(len(set(masks[k])),size)
                        self.assertTrue(set(masks[k])<=set(masks["full"]))
        self.assertEqual(total,1152)
