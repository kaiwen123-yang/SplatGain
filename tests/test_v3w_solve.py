import unittest

import torch

from splatgain.v3w_solve import eliminate, RaySolver


class SchurTest(unittest.TestCase):
    def test_dense_equations(self):
        torch.manual_seed(117)
        J = torch.randn(2,9,6,dtype=torch.double)
        r = torch.randn(2,9,4,dtype=torch.double)
        w = torch.rand_like(r)+.02
        a = torch.rand_like(r[...,0])+.2
        c = torch.rand_like(a)+.2
        d = torch.rand(2,6,dtype=torch.double)+.2
        x,s,b,_ = eliminate(J,r,w,a,c,d)
        for n in (0,1):
            eye = torch.eye(9,dtype=torch.double)
            B = torch.cat([-J[n],eye,-eye],1)
            H = torch.diag(torch.cat([d[n],w[n].sum(1),a[n]])) + B.T @ (c[n,:,None]*B)
            rhs = torch.cat([torch.zeros(6,dtype=torch.double),(w[n]*r[n]).sum(1),torch.zeros(9,dtype=torch.double)])
            torch.testing.assert_close(torch.cat([x[n],s[n],b[n]]),torch.linalg.solve(H,rhs),atol=2.e-11,rtol=2.e-11)
        no = eliminate(J,r,w*0.,a,c,d)
        self.assertTrue(all(u.count_nonzero()==0 for u in no))

    def test_derivative(self):
        torch.manual_seed(118)
        J = torch.randn(1,3,6,dtype=torch.double)
        r = torch.randn(1,3,2,dtype=torch.double)
        w,a,c,d = [(torch.rand(*shape,dtype=torch.double)+.1).requires_grad_()
                   for shape in ((1,3,2),(1,3),(1,3),(1,6))]
        self.assertTrue(torch.autograd.gradcheck(lambda *p: eliminate(J,r,*p)[:3],(w,a,c,d)))

    def test_capacities(self):
        torch.set_num_threads(1)
        init = []
        for method in ("attention","pool","external"):
            torch.manual_seed(119)
            net = RaySolver(method,48,4)
            init.append(torch.cat([p.flatten() for p in net.parameters()]))
            f = torch.randn(2,6,4,32)
            z,local = net.tokens(f)
            a,p = net.heads_at(z,local,0)
            self.assertEqual(a.shape,(2,24,11))
            self.assertEqual(p.shape,(2,6))
            update = torch.randn(2,7,16)
            result = net.finish(z,update)
            if method=="external":
                torch.testing.assert_close(result,net.finish(z,update*0.))
        for v in init[1:]:
            torch.testing.assert_close(init[0],v,rtol=0.,atol=0.)
