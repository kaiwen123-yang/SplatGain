import unittest
import numpy as np
from scipy.optimize import linprog
from experiments.v7_envelope import limits,absorption,feasible,intensity,hits


class Envelope(unittest.TestCase):
    def test_linear_program(self):
        sample=np.random.default_rng(28477)
        for n in (1,2,4,8,14):
            for i in range(15):
                z=np.sort(sample.uniform(.21,7.,n))
                cap=sample.uniform(0.,1.,n)
                if i==0:
                    cap[:]=.01
                if i==1:
                    cap[:]=0.
                    cap[-1]=.5
                present,low,high=limits(cap,z)
                A=np.eye(n)+cap[:,None]*np.tril(np.ones((n,n)),-1)
                for sign,expected in ((1.,low),(-1.,high)):
                    result=linprog(sign*z,A_ub=A,b_ub=cap,A_eq=np.ones((1,n)),b_eq=[.5],bounds=(0,None))
                    self.assertEqual(bool(result.success),bool(present))
                    if present:
                        self.assertAlmostEqual(expected,2.*sign*result.fun,places=7)

    def test_thresholds_and_termination(self):
        rng=np.random.default_rng(1093)
        z=np.sort(rng.uniform(.1,7.,(950,22)),axis=-1)
        a=rng.uniform(0.,.9,z.shape)
        d,t=intensity(a*rng.random(a.shape),z)
        ok,lo,hi=limits(a,z)
        selected=t>=.5
        self.assertTrue((ok[selected]).all())
        self.assertTrue(((lo<=d+1.e-8)&(d<=hi+1.e-8))[selected].all())
        with self.assertRaises(ValueError):
            limits(a,z[:,::-1])

    def test_cross_section(self):
        depth=np.array([[[2.],[1.],[2.]],[[2.],[1.],[2.]],[[2.],[2.],[2.]]])
        alpha=np.full_like(depth,.55)
        alpha[1,0,0]=.499
        ref=depth[...,0]
        measure=feasible(alpha,depth,ref)
        self.assertEqual(measure["envelope"].tolist(),[True,False,False])
        z,a=intensity(alpha,depth)
        self.assertTrue(np.array_equal(measure["envelope"],hits(z,a,ref)))


if __name__=="__main__":
    unittest.main()
