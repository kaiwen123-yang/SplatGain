from hashlib import sha256
import unittest
import numpy as np
from splatgain.v3az_response import recover, response
try:
    import torch
except ImportError:
    torch=None


class CameraTrust(unittest.TestCase):
    def test_recover_exact_and_reject_unidentifiable(self):
        s=np.zeros((4,14),np.float32)
        s[:,10]=(.78,.17,.2,.2)
        t=s.copy()
        t[:,10]=np.rint(np.array([.78*.55,.17*.55,.8,0.])*255.)/255.
        intents=np.array([[.45,.75],[0.,-.25],[0.,-.25]],dtype="f")
        h=sha256(intents.tobytes()).hexdigest()
        ids=np.array([0,0,1,5])
        np.testing.assert_array_equal(recover(s,t,ids,3,h),intents)
        with self.assertRaises(ValueError):
            recover(s,t,ids,3,"0"*64)
        t[1,10]=np.rint(.17*255.)/255.
        with self.assertRaises(ValueError):
            recover(s,t,ids,3,h)
        s[1,10]=t[1,10]=.0
        with self.assertRaises(ValueError):
            recover(s,t,ids,3,h)

    @unittest.skipUnless(torch,"requires torch")
    def test_fixed_action_penalized_solve_and_envelope(self):
        torch.manual_seed(9)
        torch.set_num_threads(1)
        for j in range(48):
            L=torch.randn(15,12,dtype=torch.double)
            H=L.T@L+torch.eye(12,dtype=torch.double)
            U=torch.randn(40,12,dtype=torch.double)
            f=torch.randn(12,dtype=torch.double)
            a=torch.randn(20,2,dtype=torch.double)
            B=torch.linalg.cholesky(H)
            y=torch.linalg.solve(B,f)
            W=torch.linalg.solve(B,U.T).T
            x0=torch.linalg.solve(H,f)
            v=U.T@a.flatten()
            cost=lambda x:.5*x@(H@x)-x@(f-v)
            for t in (0.,.1,.25,.5,.75,1.):
                result,gain=response(B,y,W,a,t)
                x=result[6:]
                if t>0.:
                    rho=1./t-1.
                    direct=torch.linalg.solve((1.+rho)*H,f-v+rho*H@x0)
                else:
                    direct=x0
                torch.testing.assert_close(x,direct)
                torch.testing.assert_close(cost(x0)-cost(x),gain)
                self.assertEqual(int(result[:6].count_nonzero()),0)
