"""An affine attenuation remains one Gaussian and has a signed centre displacement."""
import unittest
import torch
from splatgain.v9_trim import proposal,quadrature,shift_field,correct
from splatgain.v9_options import covariance


class TrimTests(unittest.TestCase):
    def test_distribution(self):
        torch.manual_seed(82)
        n=64
        g=torch.randn(n,14,dtype=torch.double)
        g[:,3:7]=torch.nn.functional.normalize(g[:,3:7],dim=1)
        g[:,7:10]=.08+.1*torch.rand(n,3)
        g[:,10]=.8
        b=torch.nn.functional.normalize(torch.randn(n,3,dtype=torch.double),dim=1)
        eta=torch.rand(n,dtype=torch.double)*2.5
        y,m=shift_field(g,b,eta)
        w,i,j,k=g[:,3:7].unbind(1)
        X=torch.stack((1.-2.*(j*j+k*k),2.*(i*j+w*k),2.*(i*k-w*j)),1)
        Y=torch.stack((2.*(i*j-w*k),1.-2.*(i*i+k*k),2.*(j*k+w*i)),1)
        N=torch.linalg.cross(X,Y,dim=-1)
        u=torch.randn(n,20,3,dtype=torch.double)
        p=g[:,None,:3]+(u*g[:,None,7:10])@torch.stack((X,Y,N),1)
        val=(b[:,None,1:]*u[...,:2]).sum(-1)+b[:,0,None]
        desired=g[:,10,None]*torch.exp(-.5*(u.square().sum(-1)+eta[:,None]*val.square()))
        distance=p-y[:,None,:3]
        q=(distance@torch.linalg.inv(covariance(y))*distance).sum(-1)
        actual=y[:,10,None]*torch.exp(-.5*q)
        torch.testing.assert_close(actual,desired,atol=5.e-13,rtol=5.e-13)
        self.assertTrue((m<=1.).all())

    def test_exact_moments(self):
        x,w=quadrature(torch.zeros(1,dtype=torch.double))
        torch.testing.assert_close(x.T@(x*w[:,None]),torch.eye(3,dtype=torch.double))
        self.assertAlmostEqual(float((x[:,2]**4*w).sum()),3.)

    def test_one_sided_and_missing(self):
        votes=torch.zeros(4,2,9,3)
        votes[0,:,:3,0]=5.
        votes[0,:,6:,1:]=5.
        votes[1,0,6:,1:]=5.
        votes[2,:,:,0]=8.
        votes[3,:,:,1:]=4.
        b,a=proposal(votes,"paired")
        self.assertEqual((a>0.).tolist(),[True,False,False,True])
        self.assertGreater(b[0,0]*b[0,1],0.)
        self.assertGreater(proposal(votes,"pooled")[1][1],0.)
        g=torch.zeros((4,14))
        g[:,3]=1.
        g[:,7:10]=.1
        g[:,10]=.8
        y,_=correct(g,votes,"paired")
        m,_=correct(g,votes,"reversed")
        self.assertLess(y[0,0],0.)
        self.assertEqual(float(y[0,0]),-float(m[0,0]))
        self.assertTrue(torch.equal(y[1:3],g[1:3]))
        g[:,7:9]*=50.
        protected,_=correct(g,votes,"bounded")
        self.assertAlmostEqual(float(protected[0,:3].norm()),.02,places=6)


if __name__=="__main__":
    unittest.main()
