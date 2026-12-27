"""Independent double precision finite changes of the sensor-weighted termination CDF."""
import os
import subprocess
import unittest
import numpy as np


def score(depth,z,a,scale,early,terminal):
    # Analytic integral after a monotone change of variable, including large
    # intervals containing several tied hits or the reference itself.
    u=(z-depth)/scale
    x=np.where(u<=0,.5*np.exp(np.minimum(0,u)),1.-.5*np.exp(np.minimum(0,-u)))
    p=np.r_[0,x,1.+terminal]
    t=np.r_[1,np.cumprod(1.-a)]
    return (early*np.diff(np.minimum(p,.5))@(1-t)**2 + np.diff(np.maximum(p,.5))@t**2)


def example(x,mode):
    y,u=np.mgrid[0:8,0:8].astype("d")
    depth=np.where(u==0,0.,np.where(u<4,2.,1.76))
    target=np.stack([55+13*u,85+8*y,np.full_like(y,105)],-1)/255.
    rgb=np.zeros_like(target)
    trans=np.ones_like(depth)
    radius=np.array([1.1,1.8,2.2,1.6])*np.exp(x[:,1])
    peak=np.array([.38,.59,.54,.77])*np.exp(x[:,0])
    z=np.array([1.72,1.985,2.035,2.4])
    opacity=[]
    for i in range(4):
        power=((u-2.2-.62*i)**2+(y-3.4+.25*i)**2)/(2*(radius[i]**2+.09/16.))
        a=peak[i]*np.exp(-power)
        a[(power>5.55)|(a<1./255.)]=0.
        assert (trans*(1.-a)>=.0001).all()
        opacity.append(a)
        rgb+=(trans*a)[...,None]*np.array([.12+.2*i,.65-.14*i,.22+.06*i])
        trans*=1.-a
    rgb+=.05*trans[...,None]
    colour=6.*np.square(rgb-target).sum()
    alpha=np.stack(opacity,axis=2)
    loss=0.
    for i,j in zip(*np.nonzero(depth),strict=True):
        d=depth[i,j]
        loss+=4.*score(d,z,alpha[i,j],1.5*min(.15,.025+.008*d*d),2.,.25)
    return (colour if mode!=1 else 0.)+(loss if mode!=0 else 0.)


class TestRangeLoss(unittest.TestCase):
    def test_cancellation_and_empty(self):
        # Identical conditional expected depth, with or without a true termination.
        far=score(2.,np.array([1.,3.]),np.array([.4,2./3.]),.1,2.,.25)
        middle=score(2.,np.array([2.]),np.array([.8]),.1,2.,.25)
        self.assertGreater(far,middle)
        self.assertAlmostEqual(middle,.75*.2**2)
        self.assertAlmostEqual(score(2.,np.array([]),np.array([]),.1,2.,.25),.75)
        self.assertAlmostEqual(score(2.,np.array([2.,2.]),np.array([.6,.5]),.1,2.,.25),middle)

    def test_swept_derivative_and_local_bound(self):
        rng=np.random.default_rng(719)
        for _ in range(256):
            n=int(rng.integers(2,15))
            dist=np.sort(rng.uniform(-2.,2.,n))
            a=rng.uniform(.02,.85,n)
            q=rng.normal(size=n)
            p=np.r_[0.,np.where(dist<0,.5*np.exp(dist),1.-.5*np.exp(-dist)),1.25]
            early=2.*np.diff(np.minimum(p,.5))
            late=np.diff(np.maximum(p,.5))
            trans=np.r_[1.,np.cumprod(1.-a)]
            rho=a/(1.-a)
            J=-trans[:,None]*np.tri(n+1,n,-1)*rho[None,:]
            g=2.*J.T@(early*(trans-1.)+late*trans)
            h=1.e-6
            f=lambda w:score(0.,dist,a*np.exp(w*q),1.,2.,.25)
            self.assertAlmostEqual(g@q,(f(h)-f(-h))/(2.*h),places=7)
            bound=2*rho*np.flip(np.cumsum(np.flip(((early+late)*trans**2)[1:]*rho.cumsum())))
            GN=2.*J.T@((early+late)[:,None]*J)
            self.assertGreaterEqual(np.linalg.eigvalsh(np.diag(bound)-GN).min(),-1.e-12)

    @unittest.skipUnless(os.getenv("SG_RANGE_PROBE"),"requires the native ordered CDF kernel")
    def test_cuda_colour_absorption_and_width(self):
        data=np.loadtxt(subprocess.check_output([os.environ["SG_RANGE_PROBE"]]).splitlines())
        self.assertEqual(data.shape,(12,9))
        for a,i,dx,dy,h0,h1,h2,s,t in data:
            estimate=[]
            for j in range(2):
                e=np.zeros((4,2))
                e[int(i),j]=1.e-5
                estimate.append((example(e,int(a))-example(-e,int(a)))/2.e-5)
            np.testing.assert_allclose([dx,dy],estimate,rtol=3.e-5,atol=6.e-5)
            self.assertGreater(h0*h2-h1*h1,-1.e-4)
            self.assertLessEqual(s*dx+t*dy,1.e-6)
        np.testing.assert_allclose(data[:4,2:4]+data[4:8,2:4],data[8:,2:4],atol=5.e-5)


if __name__=="__main__":
    unittest.main()
