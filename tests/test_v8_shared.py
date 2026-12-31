import unittest
import torch
from splatgain.v8_shared import links,solve
from splatgain.v8_schur import eliminate


class SharedSystem(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(328)
        self.x = torch.randn(3,7,48,dtype=torch.double)
        self.x[:,:,7:10] = torch.nn.functional.normalize(self.x[:,:,7:10],dim=-1)
        self.p = dict(ids=torch.randint(6,(3,7,2)),camera=torch.tensor([[0]*7,[0]*7,[1]*7]),
                      x=self.x,axial=torch.nn.functional.normalize(self.x[:,:,:3],dim=-1))
        self.graph = links(self.p,iterations=50)
        j = torch.randn(3,7,6,dtype=torch.double)
        r,b = torch.randn(2,3,7,dtype=torch.double)
        w,l,m,p = 1.+torch.rand(4,3,7,dtype=torch.double)
        d = 1.+torch.rand(3,6,dtype=torch.double)
        self.args = (r,j,b,w,l,m,p,d)

    def test_equals_full_weighted_least_squares(self):
        g = self.graph
        r,j,b,w,l,m,p,d = self.args
        M = r.new_zeros(r.numel(),g.cameras*6+g.points)
        q = r.new_zeros(M.shape[1])
        reg = q.clone()
        for i in range(len(r)):
            cam = int(g.camera[i])*6
            reg[cam:cam+6] += d[i]
            for k in range(r.shape[1]):
                z = i*r.shape[1]+k
                u,v = int(g.old[i,k])+g.cameras*6,int(g.new[i,k])+g.cameras*6
                M[z,cam:cam+6] = j[i,k]
                M[z,u] = g.incidence[i,k]
                M[z,v] = b[i,k]
                reg[u] += l[i,k]
                reg[v] += m[i,k]
                q[v] += m[i,k]*p[i,k]
        A = M.T*w.flatten()[None]
        full = torch.linalg.solve(A@M+torch.diag(reg), A@r.flatten()+q)
        result, err = solve(*self.args,g,diagnostics=True)
        self.assertLess(float(err),1.e-6)
        vec = full[g.cameras*6:]
        for a0,b0 in [(result.twist,full[:g.cameras*6].view(-1,6)[g.camera]),
                      (result.new,vec[g.new]),(result.old,vec[g.old])]:
            torch.testing.assert_close(a0,b0,atol=1.e-6,rtol=1.e-6)
        self.assertTrue(torch.equal(result.twist[0],result.twist[1]))

    def test_no_links_and_unit_incidence(self):
        p = links(self.p,"piece",iterations=60)
        p = p._replace(incidence=torch.ones_like(p.incidence))
        a = solve(*self.args,p)
        b = eliminate(*self.args)
        for u,v in zip(a[:4],b[:4],strict=True):
            torch.testing.assert_close(u,v,atol=3.e-6,rtol=3.e-6)

    def test_differentiable_iterations(self):
        g = self.graph._replace(iterations=4)
        p = self.args[6].detach().requires_grad_()
        f = lambda x:solve(*self.args[:6],x,self.args[-1],g).old
        self.assertTrue(torch.autograd.gradcheck(f,(p,),fast_mode=True))

    def test_empty_right_hand_side(self):
        a = list(self.args)
        a[0] = a[0]*0.
        a[6] = a[6]*0.
        z = solve(*a,self.graph)
        self.assertTrue(torch.isfinite(z.old).all())
        self.assertFalse(z.old.any())
        self.assertFalse(z.twist.any())
