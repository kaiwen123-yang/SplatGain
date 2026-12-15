import json
from pathlib import Path
import sys
import unittest
import numpy as np

from splatgain.occlusion import Occlusion


@unittest.skipUnless(sys.platform=="linux","Linux reference kernel")
class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.op = Occlusion()

    def test_direction_and_layer_separation(self):
        # One nonzero pixel. The second surface is seen through the first.
        p = np.array([[8,9,1.,.001,0,.001,.6,0,0,0],[8,9,2.,.001,0,.001,.8,0,0,0]])
        groups = np.array([5,8])
        args = np.arange(2),groups,groups,np.full((120,160),2.)
        local,e,v = self.op.screen(p,*args)
        self.assertAlmostEqual(local[5,0],.6)
        self.assertAlmostEqual(local[8,1],.32)
        self.assertAlmostEqual(e[5,8,0],-np.log(.4)*.32)
        self.assertAlmostEqual(e[5,8,1],e[5,8,0])
        self.assertEqual(e[8,5,0],0)
        p[:,2] = 2.
        _,e,_ = self.op.screen(p,np.array([1,0]),*args[1:])
        self.assertGreater(e[8,5,0],0)
        self.assertEqual(e[...,1].sum(),0.)

    def test_exact_finite_difference_log_thickness(self):
        rng = np.random.default_rng(77)
        n = 32
        p = np.zeros((n,10))
        p[:,:2] = rng.normal([80.,60.],1.,(n,2))
        p[:,2] = rng.uniform(.7,4.,n)
        p[:,3:6] = [.8,.15,1.1]
        p[:,6] = rng.uniform(.1,.8,n)
        g = np.arange(n)%4
        _,edges,vis = self.op.screen(p,np.arange(n),g,g,np.ones((120,160)))
        # Single pixel profiles: log(tau) perturbation is not a peak-logit perturbation.
        # Independent dense integration checks every off-diagonal entry on the full support.
        yy,xx = np.mgrid[45:76,65:96]
        tau = []
        for u,v,z,a,b,c,peak,*_ in p:
            x,y = xx-u,yy-v
            q = (c*x*x+a*y*y-2*b*x*y)/(a*c-b*b)
            tau.append(-np.log1p(-peak*np.exp(-.5*q)*(q<=64)))
        def value(k,s):
            total = np.zeros(4)
            T = np.ones_like(xx,dtype=float)
            for i in np.argsort(p[:,2]):
                rest = np.exp(-tau[i]*np.exp(s*(g[i]==k)))
                total[g[i]] += (T*(1.-rest)).sum()
                T *= rest
            return total
        np.testing.assert_allclose(vis[:4],value(0,0.),atol=1.e-10)
        for k in range(4):
            d = (value(k,1.e-5)-value(k,-1.e-5))/2.e-5
            ids = np.arange(4)!=k
            np.testing.assert_allclose(edges[k,:4,0][ids],-d[ids],atol=1.e-8)

    def test_old_foreground_and_invalid_depth(self):
        g = np.array([-1,3])
        p = np.array([[0,0,1.,.001,0,.001,.8,0,0,0],[0,0,2.,.001,0,.001,.5,0,0,0]])
        a,e,_ = self.op.screen(p,np.arange(2),g,np.array([1,3]),np.zeros((120,160)))
        self.assertEqual(e.sum(),0)
        self.assertAlmostEqual(a[3,3],.1)
        with self.assertRaises(ValueError):
            self.op.screen(p,np.arange(2),g,np.array([1,48]),np.zeros((120,160)))


class GraphChecks(unittest.TestCase):
    def test_fixed_and_reassigned(self):
        root = Path(__file__).resolve().parents[1]/"results/s4"
        fixed,moved = [json.loads((root/(k+".json")).read_bytes())["clips"] for k in ("graph","regroup")]
        for n,f in fixed.items():
            self.assertEqual(f["edges"],moved[n]["edges"])
            self.assertEqual(f["diagonal"],moved[n]["diagonal"])
            self.assertEqual(f["drift"][0]["graph_l1"],0)
            self.assertGreater(f["edges"][0],f["edges"][1])
            for a,b in zip(f["drift"][1:],moved[n]["drift"][1:],strict=True):
                self.assertLess(a["graph_l1"],b["graph_l1"])
                self.assertEqual(a["wide_flips"],b["wide_flips"])
