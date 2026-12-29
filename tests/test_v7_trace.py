import unittest
import numpy as np
from experiments.v7_parallax import geometry,project
from experiments.v7_trace import source_hit,test as measured
from experiments.v7_rays import reconstruct


class Visibility(unittest.TestCase):
    def test_parallax(self):
        # The same XYZ triplet is a ridge in one view but not in a translated view.
        K=np.array([[100.,0,30],[0,100,15],[0,0,1]])
        P=np.eye(4)
        poses=np.repeat(P[None],2,0)
        poses[1,0,3]=.16
        z=np.zeros((2,31,61),dtype=np.uint16)
        z[0,15,[27,30,33]]=[10000,5000,10000]
        z[1,15,[19,14,25]]=[10000,5000,10000]
        xyz=np.array([[[27,15,1],[30,15,1],[33,15,1]]])
        ref=np.array([[2,1,2]])
        params=[100,100,30,15]
        match,uv,obs=project(xyz,ref,K,P,params,poses,z)
        self.assertTrue(match.all())
        seen=geometry(match,uv,obs,3)
        self.assertTrue(seen["local"].all())
        alt=geometry(match[1:],uv[1:],obs[1:],3)
        self.assertTrue(alt["both"].all())
        self.assertFalse(alt["opposite"].any())
        self.assertFalse(alt["local"].any())
        np.testing.assert_array_equal(source_hit(uv.transpose(1,0,2,3),obs.transpose(1,0,2),z)[0].T,match)

    def test_order(self):
        meta=dict(tile_size=16,width=1,isect_offsets=np.array([[0]]),flatten_ids=np.array([2,0,1]),
            means2d=np.full((3,2),.5),conics=np.tile([1,0,1],(3,1)),depths=np.array([2,3,1]))
        g=np.ones((3,14))
        g[:,10]=[.6,.5,.5]
        t=reconstruct(meta,g,np.array([0]),np.array([2.]),2,1)
        self.assertAlmostEqual(t["alpha"][0],.9)
        self.assertAlmostEqual(t["ed"][0],1.4/.9)
        self.assertAlmostEqual(t["back"][0],.6)
        self.assertAlmostEqual(t["inserted"][0],.5)
        self.assertAlmostEqual(t["supported"][0],.3)
        self.assertEqual(t["median"][0],1)
        self.assertEqual(t["candidate"][0],2)
        self.assertEqual(t["max_weight"][0],1)

    def test_joint(self):
        ref=np.array([[2.,1.,2.],[1.13,1.,1.13],[2.,1.,2.]])
        values=np.array([[2.,1.,2.],[1.06,1.06,1.06],[2.,0.,2.]])
        a,b=measured(values,ref)
        self.assertEqual(a.tolist(),[True,True,False])
        self.assertEqual(b.tolist(),[True,False,False])
