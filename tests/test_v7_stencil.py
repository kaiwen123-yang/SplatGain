import unittest
import torch
from splatgain.v7_stencil import axes,alter,projection,polynomial,choose,LEVELS,GRID


class Directional(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(744)
        self.n=83
        g=torch.rand(self.n,14,dtype=torch.float64)
        g[:,7:10]+=.1
        g[:,3:7]=torch.nn.functional.normalize(g[:,3:7],dim=1)
        g[:,10]+=.01
        self.g=g
        self.axis=torch.arange(len(g))%3
        self.a=torch.rand(self.n,dtype=g.dtype)*10.
        self.b=torch.randn(self.n,dtype=g.dtype)
        self.ids=torch.arange(len(g))
        self.f=alter(g,self.axis,self.a,self.b)

    def test_identity_and_3d(self):
        g=self.g
        f=self.f
        u=torch.randn(len(g),3,dtype=g.dtype)
        P=g[:,:3]+(axes(g)@u[...,None]).squeeze(-1)
        v=torch.linalg.solve(axes(f),P-f[:,:3])
        source=g[:,10].log()-.5*u.square().sum(-1)
        target=f[:,10].log()-.5*v.square().sum(-1)
        expected=self.a*(self.b+u[self.ids,self.axis]).square()
        torch.testing.assert_close(source-target,expected)
        torch.testing.assert_close(g,alter(g,self.axis,self.a*0.,self.b),atol=0.,rtol=0.)
        with self.assertRaises(ValueError):
            alter(g,self.axis,-self.a,self.b)

    def test_projected_exponent(self):
        g=self.g
        J=torch.randn(self.n,2,3,dtype=g.dtype)
        p=torch.randn(self.n,2,dtype=g.dtype)
        def measurement(field):
            M=J@axes(field)
            Q=torch.linalg.inv(M@M.transpose(1,2)+.09*torch.eye(2,dtype=g.dtype))
            residual=p-(J@(field[:,:3]-g[:,:3])[...,None]).squeeze(-1)
            log_alpha=field[:,10].log()-.5*(residual*(Q@residual[...,None]).squeeze(-1)).sum(-1)
            return M,Q,log_alpha
        M,Q,base=measurement(g)
        _,_,after=measurement(self.f)
        slope,variance=projection(M,Q)
        m=(slope@p[...,None]).squeeze(-1)[self.ids,self.axis]
        v=variance[self.ids,self.axis]
        reduction=self.a*(m+self.b).square()/(1.+2.*self.a*v)
        torch.testing.assert_close(base-after,reduction)
        self.assertTrue((reduction>=0.).all())

    def test_quartic(self):
        n=23
        w=torch.rand(n,6,3,15,dtype=torch.float64)
        m=torch.randn_like(w)
        v=torch.rand_like(w[...,0])
        wanted=torch.rand_like(w)*2.
        raw=torch.stack([(w*m**k).sum(-1)for k in range(5)]+[(w*wanted*m**k).sum(-1)for k in range(3)],-1)
        widths=w.new_tensor(GRID)
        biases=w.new_tensor(LEVELS)
        coeff=polynomial(raw,v).sum(1)
        pred=coeff@torch.stack([biases**k for k in range(5)])
        d=widths/(1.+2.*v[...,None]*widths)
        result=d[...,None,None]*(m[...,None,None,:]+biases[:,None]).square()
        direct=(w[...,None,None,:]*(wanted[...,None,None,:].square()-
                     (result-wanted[...,None,None,:]).square())).sum((1,-1))
        torch.testing.assert_close(pred,direct)
        _,scale,shift,value=choose(coeff,ridge=0.)
        torch.testing.assert_close(value,direct.flatten(1).amax(1).clamp_min(0.))
        a,b,c,z=choose(coeff,centered=True)
        self.assertTrue((c==0.).all())


if __name__=="__main__":
    unittest.main()
