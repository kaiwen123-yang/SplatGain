"""Counterfactual optical checks independent of the implementation's derivative traversal."""
import os
import subprocess
import unittest
import numpy as np


def risk(x,mode):
    y,u=np.mgrid[0:8,0:8].astype("d")
    d=np.where(u==0.,0.,np.where(u<4.,2.,1.76))
    truth=np.stack([55+13*u,85+8*y,105+u*0.],-1)/255.
    z=np.array([1.72,1.985,2.035,2.4])
    radii=np.array([1.1,1.8,2.2,1.6])*np.exp(x[:,1])
    alpha=np.array([.38,.59,.54,.77])*np.exp(x[:,0])
    num=np.arange(4)
    q=((u[...,None]-2.2-.62*num)**2+(y[...,None]-3.4+.25*num)**2)/(2.*(radii**2+.09/16))
    a=np.exp(-q)*alpha
    a[(q>5.55)|(a<1/255.)]=0.
    acc=np.cumprod(1.-a,axis=-1)
    assert np.min(acc)>.0001
    w=a*np.concatenate([np.ones_like(acc[:,:,:1]),acc[:,:,:-1]],axis=-1)
    rgb=w@np.c_[.12+.2*num,.65-.14*num,.22+.06*num]+.05*acc[:,:,-1:]
    m=w.sum(-1)
    t=(z-d[...,None])/(.025+.008*d[...,None]**2)
    h=np.exp(-.5*t**2)
    hit=(w*h).sum(-1)
    front=(w*(1.-h)*(t<0.)).sum(-1)
    gap=np.maximum(0.,np.abs((w*t).sum(-1))-.8*m)
    geom=np.log(1.02/(.02+hit))+.6*front+.25*(np.sqrt(1.+gap*gap)-1.+2*np.maximum(.7-m,0.)**2)
    return (geom[d>0.].sum() if mode!=0 else 0.)+(6.*np.square(rgb-truth).sum() if mode!=1 else 0.)


class TestRemoval(unittest.TestCase):
    def test_full_deletion_and_replacement(self):
        rng=np.random.default_rng(42)
        a=rng.uniform(.03,.89,(4096,6))
        p=rng.normal(size=(4096,6,7))
        last=rng.normal(size=(4096,7))
        def compose(t):
            acc=(1.-t).cumprod(1)
            T=np.c_[np.ones(len(t)),acc[:,:-1]]
            vals=(T*t)[...,None]*p
            return T,vals,vals.sum(1)+acc[:,-1:]*last
        T,y,x=compose(a)
        for k in range(a.shape[1]):
            step=(T[:,k:k+1]*p[:,k]+y[:,:k].sum(1)-x)*(a[:,k:k+1]/(1.-a[:,k:k+1]))
            remove=a.copy()
            remove[:,k]=0.
            np.testing.assert_allclose(x-step,compose(remove)[2],atol=4.e-14,rtol=0.)
            new=rng.uniform(.01,.97,len(a))
            remove[:,k]=new
            np.testing.assert_allclose(x+step*(new/a[:,k]-1.)[:,None],compose(remove)[2],atol=1.e-13,rtol=0.)

    def test_zero_moment_and_composition_cutoff(self):
        # An exactly correct moment can coexist with no near-surface absorption.
        w=np.array([.4,.4])
        delta=np.array([-10.,10.])
        self.assertAlmostEqual(w@delta,0.)
        self.assertLess(w@np.exp(-.5*delta**2),1.e-20)
        # Contributions after early termination can return on removal.
        def read(a):
            t=1.
            n=0
            for x in a:
                if (1.-x)*t<.0001:
                    break
                t*=1.-x
                n+=1
            return n
        self.assertEqual(read([.997,.98,.72]),1)
        self.assertEqual(read([0.,.98,.72]),3)

    def test_margin_coverage(self):
        rng=np.random.default_rng(155)
        alphas=rng.uniform(.0,.4,(8192,8))
        m=alphas.sum(1)
        d=rng.uniform(-.3,.3,(8192,8))
        z=(d*alphas).sum(1)
        self.assertTrue(np.array_equal(np.abs(z)<=.1*m,np.abs(z/m)<=.1))
        self.assertTrue(np.array_equal((np.abs(z)<=.1*m)&(m>=.5),
                          (np.maximum(abs(z)-.1*m,0.)+np.maximum(.5-m,0.)==0.)))

    @unittest.skipUnless(os.environ.get("SG_ORDERED_PROBE"),"requires native ordered probe")
    def test_device(self):
        report=np.loadtxt(subprocess.check_output([os.environ["SG_ORDERED_PROBE"]]).splitlines())
        self.assertEqual(report.shape,(12,9))
        for a,i,dx,dy,h00,h01,h11,sx,sy in report:
            ref=[]
            for k in range(2):
                e=np.zeros((4,2))
                e[int(i),k]=1.e-5
                ref.append((risk(e,a)-risk(-e,a))/(2.e-5))
            np.testing.assert_allclose([dx,dy],ref,rtol=2.e-5,atol=4.e-5)
            self.assertGreater(h00*h11-h01*h01,-.00001)
            self.assertLessEqual(sx*dx+sy*dy,1.e-5)
        np.testing.assert_allclose(report[:4,2:4]+report[4:8,2:4],report[8:,2:4],atol=.00005)

    @unittest.skipUnless(os.environ.get("SG_ORDERED_LIB"),"requires CUDA")
    def test_abi_and_mask(self):
        from splatgain.v3am_consensus import fit
        shape=(2,120,160)
        z=np.full(shape,10000,"u2")
        c=np.full((*shape,3),135,"u1")
        K=np.array([[130.,0.,79.5],[0.,130.,59.5],[0.,0.,1.]])
        T=np.tile(np.eye(4),(2,1,1))
        g=np.zeros((3,14),"f")
        g[:,2]=[1.4,2.,2.1]
        g[:,3]=1.
        g[:,7:10]=[.08,.08,.016]
        g[:,10]=[.9,.6,0.]
        g[:,11:]=.5
        cfg=(3,3,1,1.,.6,.25,0.,1.,.8,.7,.65)
        data=(os.environ["SG_ORDERED_LIB"],g,T,K,c,z)
        self.assertTrue(np.array_equal(fit(*data),g))
        other=fit(*data,ordered=cfg)
        self.assertTrue(other[0,10]<g[0,10] or other[0,7]<g[0,7])
        self.assertEqual(other[2,10],0.)
        self.assertTrue(np.array_equal(g[:,:7],other[:,:7]))
        with self.assertRaises(ValueError):
            fit(*data,ordered=cfg[:-1])
