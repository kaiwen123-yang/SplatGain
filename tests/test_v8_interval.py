import itertools
import unittest
import numpy as np
import torch

from splatgain.v8_interval import moment,counterfactual,bounds,interpolate,matched,alternatives,plans


class OpticalInterval(unittest.TestCase):
    def test_change_matches_full_stack(self):
        rng=np.random.default_rng(881)
        for n in (1,2,7,19,48):
            z=np.sort(rng.uniform(.3,8.,n))
            a=rng.uniform(.004,.999,n)
            for j in range(n):
                for v in (0.,.004,.5,.999):
                    b=a.copy()
                    b[j]=v
                    np.testing.assert_allclose(moment(z,b),counterfactual(z,a,j,v),rtol=0.,atol=1.e-10)

    def test_recurrence_equals_all_vertices(self):
        rng=np.random.default_rng(702)
        for n in range(1,9):
            for _ in range(6):
                z=np.sort(rng.uniform(.3,4.,n))
                a,b=rng.uniform(0.,.999,(2,n))
                d=rng.uniform(.3,4.)
                corners=[moment(z,alpha)for alpha in itertools.product(*zip(a,b,strict=True))]
                exact=[min(x for x,y in corners),max(x for x,y in corners),
                       min(y-(d-.1)*x for x,y in corners),max(y-(d+.1)*x for x,y in corners)]
                np.testing.assert_allclose(bounds(z,a,b,d),exact,rtol=0.,atol=1.e-12)

    def test_joint_loss_with_no_single_loss(self):
        a=(.6,.6)
        z=(2.,2.)
        for j in range(2):
            alpha,m=counterfactual(z,a,j,.27)
            self.assertGreaterEqual(alpha,.5)
            self.assertAlmostEqual(m/alpha,2.)
        self.assertLess(bounds(z,a,(.27,.27),2.)[0],.5)
        self.assertGreater(bounds(z,a,(.435,.435),2.)[0],.5)

    def test_permutation_preserves_every_transition(self):
        a=np.tile(np.arange(256,dtype="i"),6)
        b=(a*9+10)//20
        cap=np.repeat([0,1,2,4,4,0],256)
        moved=matched(a,b,cap)
        self.assertGreater(int((moved!=cap).sum()),0)
        for x in (cap,moved):
            after=interpolate(a,b,x)
            self.assertTrue(np.all((b<=after)&(after<=a)))
        p,q=interpolate(a,b,cap),interpolate(a,b,moved)
        np.testing.assert_array_equal(np.sort(a*256+p),np.sort(a*256+q))

    def test_two_half_control(self):
        e=torch.zeros((3,2,2,2))
        e[0,:,0,0]=1.
        e[1,0,1,0]=1.
        e[2,:,0,1]=1.
        q=plans(torch.tensor([.6,.6,.6]),e)
        self.assertEqual(q[0].tolist(),[153]*3)
        self.assertEqual(q[1].tolist(),[69,222,153])
        self.assertEqual(q[2].tolist(),[69,153,153])
        record=alternatives([q],[torch.tensor([0,1,4],dtype=torch.int32)])
        self.assertEqual(record["bounded"][0].tolist(),[153,170,153])


if __name__=="__main__":
    unittest.main()
