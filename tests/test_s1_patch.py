import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from splatgain.regional import evidence, trial, groups, veto
try:
    import torch
except ImportError:
    torch = None
if torch is not None:
    from splatgain.patch_model import PatchReader, choose
    from splatgain.seedmap import SeedMap
    from splatgain.real.sequence import Frame
    from experiments.s1_patch import assemble


def read(name):
    return json.loads((ROOT/f"results/s1/{name}.json").read_text())["clips"]


class ReplayChecks(unittest.TestCase):
    def test_every_decision_and_horizon(self):
        first,guarded,masked = [read(k) for k in ("patch","patch_veto","patch_mask")]
        for scene,info in first.items():
            n = len(info["events"])
            self.assertEqual(info["train_frames"],28-(n-1))
            self.assertEqual(len(info["events"][0]["rows"]),21)
            for offset in ("0","1"):
                a = masked[scene][offset]
                b = guarded[scene][offset]
                self.assertEqual(len(a["events"]),n-int(offset))
                for j,(new,old) in enumerate(zip(a["events"],b["events"],strict=True)):
                    self.assertEqual(new["uid"],info["events"][j+int(offset)]["uid"])
                    self.assertEqual(new["rows"]["keep"],old["rows"]["keep"])
                    if not int(offset):
                        self.assertEqual(new["rows"]["keep"],info["events"][j]["rows"]["keep"])
                    else:
                        for method,v in new["rows"].items():
                            prior = masked[scene]["0"]["events"][j]["rows"][method]
                            self.assertEqual(v["state"],prior["state"])
                for method,t in a["paired"].items():
                    g = a if method in a["totals"] else b
                    table = np.sum([v["rows"][method]["full_10"] for v in g["events"][:n-1]],0)
                    np.testing.assert_array_equal(table.sum(0)-table.sum(1),t["full_10"]["delta"])

    def test_hard_veto(self):
        f = np.zeros((1,2,3,17),np.float32)
        f[:,:,0,2] = 3
        f[:,1,1,2] = 1
        np.testing.assert_array_equal(veto(f,multiple=True),[[0,1]])
        f[:,1,2,5] = 1
        np.testing.assert_array_equal(veto(f,np.ones((1,2),int)),[[1,0]])


@unittest.skipUnless(torch is not None,"optional PyTorch")
class PatchModelTests(unittest.TestCase):
    def test_matched_prefix_against_dense(self):
        K = np.array([[16.,0.,4.5],[0.,16.,4.5],[0.,0.,1.]])
        z = np.full((10,10),2.,dtype=np.float32)
        z[:,:5] = 1.
        f = Frame("0",0.,K,np.eye(4),np.full((10,10,3),.5,dtype=np.float32),z)
        m = SeedMap()
        m.update(f)
        h = m.fingerprint
        region = groups(m,np.ones(len(m.counts),bool),f)
        pose = f.pose.copy()
        pose[0,3] = .035
        gt = z.copy()
        gt[0] = 0
        g = Frame("1",.1,K,pose,f.rgb,gt)
        scores = evidence(m,region,g,regions=4)
        def render(mm):
            z = mm.render(g).surface_depth.numpy()
            return np.where(z==0,np.inf,z)
        base = render(m)
        for i in range(4):
            for action in (1,2,3):
                v = np.zeros(4,int)
                v[i] = action
                new = render(trial(m,region,v))
                correct = (np.abs(base-gt)<=.1)&(gt>0)
                after = (np.abs(new-gt)<=.1)&(gt>0)
                gone = np.isinf(new)&np.isfinite(base)
                target = [(after&~correct).sum(),(correct&~after).sum(),gone.sum(),
                          (gone&(gt==0)).sum(),((base<gt-.1)&(new>gt+.1)&(gt>0)).sum()]
                np.testing.assert_array_equal(scores[i,2:].reshape(3,5)[action-1],target)
        self.assertEqual(h,m.fingerprint)

    def test_empty_keys_and_permutation(self):
        torch.manual_seed(101)
        f = torch.rand(2,4,3,17)
        f[0,:2] = 0
        f[1] = 0
        coords = torch.randn(2,4,2)
        m = PatchReader("visible").eval()
        pred = m(f,coords)
        self.assertTrue(torch.isfinite(pred).all())
        self.assertFalse(choose(pred,torch.zeros(2,4)).any())
        f[0,:2,:,2:] = 100
        torch.testing.assert_close(m(f,coords)[0,2:],pred[0,2:])
        perm = [3,1,0,2]
        torch.testing.assert_close(m(f[:,perm],coords[:,perm]),m(f,coords)[:,perm])

    def test_training_fold_cannot_use_held_targets(self):
        train = dict(features=np.zeros((2,48,3,17)),counts=np.ones((2,48)),
                     targets=np.ones((1,48,2,17)))
        x,y,active = assemble({"train":train,"held":{}}, "held")
        self.assertEqual(y.shape,(1,48,3,2))
        self.assertTrue((y==1).all() and active.all() and (x==0).all())
