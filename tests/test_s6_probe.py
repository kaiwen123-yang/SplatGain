from pathlib import Path
import json
import sys
import unittest
import numpy as np
from splatgain.birth import apply,MENU
from splatgain.multiview import Probe,sample_ids,summarize
from splatgain.tiled import project,Tiled
from splatgain.multidepth import MultiDepth
from splatgain.real.sequence import Frame

ROOT = Path(__file__).resolve().parents[1]/"results/s6"


def fixture():
    rng = np.random.default_rng(66)
    n = 70
    field = dict(ids=np.arange(n,dtype=np.int64),center=rng.uniform([-.09,-.09,.6],[.09,.09,2],(n,3)).astype(np.float32),
                 orientation=np.tile(np.eye(3,dtype=np.float32),(n,1,1)),
                 log_scale=np.log(rng.uniform(.004,.055,(n,3))).astype(np.float32),
                 opacity_logit=rng.uniform(-1,2,n).astype(np.float32),rgb=rng.random((n,3)).astype(np.float32))
    field["center"][:2] = [0,0,1]
    field["center"][-1,2] = -.01
    z = np.ones((120,160))
    z[59,80] = 0.
    v = Frame("v",.1,np.array([[120.,0,80],[0,120.,60],[0,0,1]]),np.eye(4),np.zeros((120,160,3)),z)
    return field,v


@unittest.skipUnless(sys.platform=="linux","native kernel")
class ProbeTests(unittest.TestCase):
    def test_three_planes_and_neighbors_match_dense_reference(self):
        f,v = fixture()
        g = np.arange(len(f["ids"]))%3
        selected = np.arange(8,dtype=np.int64)[None]
        probe = Probe()
        actual = probe.project(f,g,selected,v)
        for col,change in enumerate((0,1,6)):
            for j in range(8):
                d,ids,_ = project(apply(f,np.where(g==g[j],change,0),np.eye(3)),v.K,v.pose,blur_var=.09/16)
                q = np.rint(d[ids==j,:2])[0].astype(int)
                a,b,c = d[:,3:6].T
                for idx,(dx,dy) in enumerate(((0,0),(-1,0),(1,0),(0,-1),(0,1))):
                    u,w = q+[dx,dy]
                    z = v.depth[w,u]
                    x,y = np.array([[u],[w]])-d[:,:2].T
                    r = (c*x*x-2*b*x*y+a*y*y)/(a*c-b*b)
                    tau = -np.log1p(-d[:,6]*np.exp(-.5*r)*(r<=64))
                    got = actual[0,j,idx]
                    offsets = [np.zeros(2),got[9:11],got[7:9]][col]
                    want = [tau[d[:,2]<z-.1].sum(),tau[d[:,2]<=z+.1].sum()]
                    np.testing.assert_allclose(got[4:6]+offsets,want,atol=2.e-6)
                    if change==0:
                        before = (d[:,2]<got[0])|((d[:,2]==got[0])&(ids<j))
                        np.testing.assert_allclose(got[2:4],[tau[ids==j][0],tau[before].sum()],atol=1.e-9)
                        self.assertAlmostEqual(got[6],tau.sum(),places=8)
        self.assertEqual(summarize(actual).shape,(1,8,22))

    def test_conditional_multidepth_equals_separate_renderer(self):
        f,v = fixture()
        g = np.arange(len(f["ids"]))%8-1
        actions = np.arange(48)%7
        engine = MultiDepth(Tiled("cpu",blur_var=.09/16))
        sources = engine.prepare(f,g,np.eye(3),v)
        base = np.r_[actions,0][g]
        original = sources(background=actions)["keep"]
        ref = engine(apply(f,base,np.eye(3)),np.full_like(g,-1),np.eye(3),v)["keep"]
        np.testing.assert_array_equal(original,ref)
        for k in range(7):
            views = sources(k,background=actions)
            np.testing.assert_array_equal(views[MENU[actions[k]]],original)
            for j in (0,3,5,6):
                field = apply(f,np.where(g==k,j,base),np.eye(3))
                expected = engine(field,np.full_like(g,-1),np.eye(3),v)["keep"]
                np.testing.assert_array_equal(expected,views[MENU[j]])
        with self.assertRaises(ValueError):
            sources(0,background=np.ones(8))

    def test_selection_and_bad_id(self):
        from splatgain.birth import regions
        f,v = fixture()
        g = regions(f,0,v)
        got = sample_ids(f,g,v,np.arange(48))
        self.assertEqual(len(np.unique(got[got>=0])),int((got>=0).sum()))
        with self.assertRaises(ValueError):
            Probe().project(f,g,np.full((1,8),9000,np.int64),v)


class Receipts(unittest.TestCase):
    def test_nested(self):
        experts = json.loads((ROOT/"experts.json").read_bytes())["fits"]
        self.assertEqual(len(experts),66)
        for row in experts:
            self.assertTrue(set(row["train"]).isdisjoint(row["outputs"]))
            self.assertEqual(row["params"],19812)
        samples = json.loads((ROOT/"probe.json").read_bytes())["clips"]
        self.assertEqual(sum(v["total"] for v in samples.values()),11213)
        self.assertEqual(sum(v["present"][3] for v in samples.values()),11053)
