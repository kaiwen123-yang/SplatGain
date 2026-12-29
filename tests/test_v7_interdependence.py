import unittest
import torch
from splatgain.v7_interdependence import kernels,bias,relational_block
from splatgain.v3ah_choices import Block


class Interaction(unittest.TestCase):
    def test_four_costs(self):
        rng=torch.Generator().manual_seed(384)
        def draw(*shape):
            return torch.randn(shape,dtype=torch.float64,generator=rng)
        p,n,c,o=2,5,6,4
        A=draw(1,p,n,2,c)
        B=draw(1,p,n,2,o)
        f=draw(1,p,n,2)
        D=draw(1,p,n,2)
        dc=draw(1,c).abs()+.2
        do=draw(1,p,o).abs()+.3
        du=draw(1,p,n).abs()+.5
        cam,old=kernels(A,B,f,D,dc,do,du)
        combined=cam+old
        count=c+o*p+n*p
        design=draw(p,n,2,count)*0.
        design[...,:c]=A[0]
        for t in range(p):
            design[t,:,:,c+t*o:c+(t+1)*o]=B[0,t]
            for r in range(n):
                design[t,r,:,c+o*p+t*n+r]=f[0,t,r]
        X=design.flatten(0,2)
        R=torch.diag(torch.cat([x.ravel()for x in (dc,do,du)]))
        base=draw(p,n,2)
        prior=draw(count)
        def loss(y):
            y=y.flatten()
            v=torch.linalg.solve(X.T@X+R,X.T@y+R@prior)
            return .5*((X@v-y).square().sum()+(v-prior)@R@(v-prior))
        start=loss(base)
        for t in range(p):
            for i in range(n):
                for j in range(i):
                    dx=base*0.;dy=base*0.
                    dx[t,i]=D[0,t,i]
                    dy[t,j]=D[0,t,j]
                    expected=loss(base+dx+dy)-loss(base+dx)-loss(base+dy)+start
                    torch.testing.assert_close(-combined[0,t,i,j],expected,atol=1.e-10,rtol=1.e-9)

    def test_permutation(self):
        torch.manual_seed(13)
        u=torch.randn(1,5,64,6,requires_grad=True)
        v=torch.randn(1,5,64,8,requires_grad=True)
        terms=(u@u.transpose(-1,-2),v@v.transpose(-1,-2))
        w=bias(terms,"joint")
        wrong=bias(terms,"scrambled")
        self.assertEqual(tuple(w.shape),(5,12,64,64))
        torch.testing.assert_close(w.roll((17,17),(-2,-1)),wrong)
        self.assertTrue(torch.equal(bias(terms,"detached"),w))
        self.assertFalse(bias(terms,"detached").requires_grad)
        self.assertEqual(float(w.detach().diagonal(dim1=-2,dim2=-1).abs().max()),0.)
        w.square().sum().backward()
        self.assertTrue(u.grad.isfinite().all()and v.grad.isfinite().all())
        self.assertGreater(float(u.grad.abs().sum()),0.)

    def test_null_limit(self):
        for pool in (True,False):
            torch.manual_seed(44)
            block=Block(48,12,pool)
            h=torch.randn(2,64,48)
            weight=torch.zeros(2,12,64,64)
            torch.testing.assert_close(relational_block(block,h,weight,pool),block(h),atol=1.e-5,rtol=1.e-5)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
