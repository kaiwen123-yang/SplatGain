import unittest
import numpy as np
from splatgain.v3as_core import peak, protect, equal_area


class CoreBound(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(3181)
        n = 4096
        self.g = g
        self.n = n
        s = g.uniform(-7.,-1.,(n,1)).astype("f")
        self.src = np.c_[s,s,s+np.float32(np.log(.2))]
        self.narrow = self.src.copy()
        self.narrow[:,:2] -= g.uniform(0.,1.5,(n,2))
        p = g.uniform(.51,.985,n)
        self.logit = (np.log(p)-np.log1p(-p)).astype("f")

    def test_arbitrary_projected_cores(self):
        # Any 2x3 projection of the aligned principal axes, including skew and pixel floor.
        P = self.g.normal(size=(self.n,2,3))*self.g.uniform(3,300,(self.n,1,1))
        def covariance(s):
            u = P*np.exp(s.astype(float))[:,None,:]
            return u@u.transpose(0,2,1)+.09*np.eye(2)
        B = covariance(self.src)
        vec = self.g.normal(size=(self.n,2,1))
        unit = vec/np.linalg.norm(vec,axis=1,keepdims=True)
        for r in (None,.5,1.,1.5):
            q = protect(self.src,self.narrow,self.logit,radius=r)
            A = covariance(q.log_scale)
            v = (np.linalg.cholesky(B)@unit)*q.radius[:,None,None]
            def alpha(C,l):
                d2 = (v.transpose(0,2,1)@np.linalg.solve(C,v))[:,0,0]
                return peak(l)*np.exp(-.5*d2)
            before,after = alpha(B,self.logit),alpha(A,q.logit)
            self.assertTrue((after >= before-1.e-7).all())
            self.assertTrue((peak(q.logit)<=.99).all())
            if r is None:
                np.testing.assert_allclose(before,.5,atol=1.e-11)
            alt = equal_area(self.src,q.log_scale)
            np.testing.assert_allclose(alt[:,:2].sum(1,dtype=float),
                                       q.log_scale[:,:2].sum(1,dtype=float),rtol=0.,atol=1.e-6)

    def test_exact_limit_no_change_and_saturation(self):
        l = np.array([np.log(9.),np.log(999.),np.log(9.)])
        s = np.zeros((3,3))
        t = np.array([[-1.5,-.1,0.],[-1.,-.3,0.],[0.,0.,0.]])
        q = protect(s,t,l,radius=1.)
        self.assertAlmostEqual(q.log_scale[0,0],-.5*np.log1p(2*np.log(1.1)))
        self.assertAlmostEqual(peak(q.logit[0]),.99)
        np.testing.assert_array_equal(q.log_scale[1:],s[1:])
        np.testing.assert_array_equal(q.logit[1:],l[1:])
        self.assertLess(peak(q.logit[0])*np.exp(-2*np.exp(-2*q.log_scale[0,0])),.9*np.exp(-2))

    def test_segment_can_still_cross_the_depth_tolerance(self):
        # At a common ray, protecting a different foreground can hurt the true back surface.
        a, b = .9, .99
        measured = lambda u: (u*1.+(1.-u)*.9*2.)/(u+(1.-u)*.9)
        self.assertGreater(measured(a),measured(b))
        self.assertLess(abs(measured(a)-1.18),.1)
        self.assertGreater(abs(measured(b)-1.18),.1)

    def test_reject_incompatible_ranges(self):
        for val in (0.,-1.,6.,np.nan):
            with self.assertRaises(ValueError):
                protect(self.src,self.narrow,self.logit,radius=val)
        with self.assertRaises(ValueError):
            protect(self.src,self.narrow,np.zeros_like(self.logit))
        with self.assertRaises(ValueError):
            protect(self.src,self.narrow+1.,self.logit)
        with self.assertRaises(ValueError):
            protect(self.src.astype("f2"),self.narrow,self.logit)
