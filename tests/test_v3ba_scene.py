import os
import unittest
import numpy as np
try:
    import torch
    from splatgain.v3ba_scene import Map,apply,screening,describe,signals,ownership
except ImportError:
    torch=None


@unittest.skipUnless(torch and os.environ.get("SG_TEMPORAL_TEST"),"needs compiled optical tables")
class TemporalRays(unittest.TestCase):
    def setUp(self):
        import sg_revisit_survey
        self.lib=sg_revisit_survey
        self.z=np.full((3,120,160),2.)
        self.K=np.array([[120.,0.,72.],[0.,120.,52.],[0.,0.,1.]])
        a=np.zeros((4,14),np.float32)
        a[:,3]=1.
        a[:,2]=[1.,2.,2.,1.25]
        a[:,7:10]=[.008,.008,.0016]
        a[:,10]=[.8,.6,.6,.5]
        self.T=np.tile(np.eye(4),(4,1,1))
        self.obj=Map(a,2,np.array([87,87,192+87,2*192+87],dtype="i4"),self.K,self.T,3)

    def test_no_negative_evidence_when_covered_or_unknown(self):
        loc,eligible,q=screening(self.lib,self.obj,self.obj.g,self.T,self.z)
        np.testing.assert_array_equal(q,[[3,0],[0,3]])
        np.testing.assert_array_equal(eligible,[1,0])
        self.assertTrue((loc[0]==np.array([87,279,471])).all())
        hidden=self.z.copy()
        hidden[0]=0.
        hidden[1]=.65
        loc,eligible,q=screening(self.lib,self.obj,self.obj.g,self.T,hidden)
        self.assertEqual(q[0,0],1)
        self.assertFalse(eligible.any())
        hidden[:2]=2.
        hidden[0,51,72]=.9
        hidden[1,53,72]=0.
        self.assertFalse(screening(self.lib,self.obj,self.obj.g,self.T,hidden)[1].any())

    def test_vote_new_assignment_and_camera_comotion(self):
        loc,e,_=screening(self.lib,self.obj,self.obj.g,self.T,self.z)
        choices=np.zeros(576,dtype="i4")
        choices[87]=3
        _,r=apply(self.obj,self.obj.g,loc,e,choices)
        self.assertEqual((r["retired"],r["admitted"]),(0,1))
        choices[471]=2
        out,r=apply(self.obj,self.obj.g,loc,e,choices)
        self.assertEqual((r["retired"],r["admitted"]),(1,1))
        self.assertEqual(float(out[0,10]),0.)
        alt=self.T.copy()
        alt[1,0,3]=.08
        new=self.obj.move(alt)
        np.testing.assert_allclose(new[:,0],[0.,0.,.08,0.],atol=1.e-7)

    def test_known_transmission_yields_expected_actions(self):
        g=self.obj.g
        _,e,_=screening(self.lib,self.obj,g,self.T,self.z)
        kernel,K,origin=self.obj.layout(g)
        probe=np.full((3,19200),-1,dtype="i4")
        probe[:,160*52+72]=np.arange(3)
        q=self.lib.trace(kernel,self.T[1:],K,self.z,origin,e,probe,2,True,1)
        np.testing.assert_allclose(np.exp(-q[:,1,0]),.2,rtol=1.e-6)
        np.testing.assert_allclose(np.exp(-q[:,0,1]),.4,rtol=1.e-6)
        np.testing.assert_allclose(np.exp(-q[:,2,0]),[.5,1.,.5],rtol=1.e-6)
        np.testing.assert_allclose(np.exp(-q[:,2,1]),[1.,.4,.4],rtol=1.e-6)
        q2=self.lib.trace(kernel,self.T[1:],K,self.z,origin,e,probe,2,False,2)
        np.testing.assert_allclose(np.exp(-q2[:,2,1]),.4,rtol=1.e-6)

    def test_replacing_the_hidden_target_never_changes_the_input(self):
        bundle=describe(self.lib,self.obj,[self.T]*5,self.z,teacher=self.z.copy(),clean=self.T)[0]
        other=describe(self.lib,self.obj,[self.T]*5,self.z,teacher=self.z.copy()*.5,clean=self.T)[0]
        for key in ("score","features","mass"):
            np.testing.assert_array_equal(bundle[key],other[key])
        self.assertGreater(abs(bundle["target"]-other["target"]).max(),.001)
        self.assertEqual(bundle["features"].shape,(5,576,55))
        self.assertAlmostEqual(float(bundle["mass"].sum()),1.,places=6)
        self.assertEqual(len(ownership(self.z)),3*1200)
