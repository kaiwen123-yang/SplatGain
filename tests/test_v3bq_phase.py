from pathlib import Path
import os
import unittest
import numpy as np
from splatgain.v3bq_phase import CENTER,FULL,QUAD,DUAL,CORNER,phase_K,produce,update


class PhaseTest(unittest.TestCase):
    def test_degree(self):
        for i in range(4):
            for j in range(4-i):
                def moment(phases):
                    return np.mean([(x-1.5)**i*(y-1.5)**j for x,y in phases])
                self.assertEqual(moment(QUAD),moment(FULL))
                self.assertEqual(moment(DUAL),moment(FULL))
        self.assertFalse(set(QUAD)&set(DUAL))
        self.assertNotEqual(np.mean([x*x for x,y in QUAD]),np.mean([x*x for x,y in CORNER]))

    def test_rays(self):
        K=np.array([[525.,0.,319.5],[0.,525.,239.5],[0.,0.,1.]])
        rng=np.random.default_rng(301)
        q=rng.uniform([0,0],[159,119],size=(300,2))
        for x,y in FULL:
            chart=phase_K(K,(x,y))
            a=(4.*q+[x,y]-K[:2,2])/K.diagonal()[:2]
            b=(q-chart[:2,2])/chart.diagonal()[:2]
            np.testing.assert_allclose(a,b,atol=3.e-15)
            # For a fixed covariance the projected 2-D quadratic at the
            # corresponding pixels must remain identical at the scaled floor.
            M=rng.normal(size=(len(q),2,3))
            A=M@M.transpose(0,2,1)+.09*np.eye(2)
            B=(M/4.)@(M/4.).transpose(0,2,1)+.09/16.*np.eye(2)
            np.testing.assert_allclose(np.linalg.inv(A)*16.,np.linalg.inv(B))

    def test_sampling(self):
        z=np.arange(640*480,dtype="u2").reshape(1,480,640)
        c=np.stack([(z%255).astype("u1")]*3,-1)
        a,b=produce(c,z,FULL)
        assert b.shape==(16,1,120,160)
        for j,(x,y) in enumerate(FULL):
            np.testing.assert_equal(z[:,y::4,x::4],b[j])
            np.testing.assert_equal(c[:,y::4,x::4],a[j])
        with self.assertRaises(ValueError):
            produce(c,z,((1,4),))

    @unittest.skipUnless(os.environ.get("SG_PHASE_TEST")=="1","needs phase and control CUDA libraries")
    def test_calibrated_reference(self):
        from splatgain.v3am_consensus import fit
        home=Path(os.environ["SG_RUN"])
        dll=home/"phases/native/libphases.so"
        ref=home/"consensus/native/libcolor.so"
        rng=np.random.default_rng(8092)
        g=np.zeros((2400,14),"f")
        g[:,:3]=rng.uniform([-.54,-.47,1.05],[.54,.47,1.25],size=(len(g),3))
        g[:,3]=1.;g[:,7:10]=[.015,.015,.003]
        g[:,10:]=rng.uniform(.06,.95,(len(g),4))
        g[:12,10]=0.
        K=np.array([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
        c=rng.integers(0,256,(7,120,160,3),dtype="u1")
        z=rng.integers(5100,6100,(7,120,160),dtype="u2")
        T=np.tile(np.eye(4),(len(c),1,1))
        T[:,0,3]=np.linspace(-.1,.1,len(c))
        for col in (False,True):
            base=fit(ref,g,T,K,c,z,optical=(0 if col else 1,1.,12.,.7,1.,2.,3),
                consensus=(1 if col else 0,2,.4))
            for phases in (1,4):
                a=update(dll,g,T,(np.stack([c]*phases),np.stack([z]*phases)),
                         [K]*phases,phases,rate=.7,colour=col)
                np.testing.assert_array_equal(g[:,:7],a[:,:7])
                np.testing.assert_allclose(a,base,atol=2.e-5,rtol=.0001)
                self.assertTrue((a[:12,10]==0.).all())


if __name__=="__main__":
    unittest.main()
