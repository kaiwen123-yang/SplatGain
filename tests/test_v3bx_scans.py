import unittest
import numpy as np

from experiments.v3bx_input import encode, low, relative, mapping
from experiments.v3bx_metrics import changes, masks, rates, evidence, masked_shape
from splatgain.v3af_shape import triples


class ScannerChecks(unittest.TestCase):
    def test_phase(self):
        depth=np.zeros((480,640))
        depth[5,9]=2.004
        depth[9,9]=8.01
        z=encode(depth)
        self.assertEqual(int(z.sum()),10020)
        self.assertEqual(int(z[1,2]),10020)
        K=np.array([[525,0,319.5],[0,525,239.5],[0,0,1]])
        ray=np.array([-.035,.4,1.])
        self.assertTrue(np.allclose((K@ray)[:2],4*(low(K)@ray)[:2]+1))

    def test_prohibit_query(self):
        with self.assertRaises(ValueError):
            mapping(None,dict(role="query"),"bonn","main")
        with self.assertRaises(ValueError):
            mapping(None,dict(role="map",mask="mask.png"),"vista","main")

    def test_relative(self):
        q=np.eye(4)
        q[:3,3]=[3,4,5]
        p=q.copy()
        p[0,3]+=1.
        np.testing.assert_allclose(relative(q,p,.256)[:3,3],[.256,0.,0.])

    def test_sign_partition_and_empty(self):
        ref=np.array([[1.,1.,1.,0.,1.,2.]])
        sensor=np.array([[2.,2.,1.,1.,0.,2.]])
        pred=np.array([[1.,2.,1.,0.,0.,0.]])
        base=np.array([[2.,1.,2.,1.,1.,2.]])
        z=masks(ref,None,sensor,None)
        data=changes(ref,sensor,pred,base,z)
        self.assertEqual([data[k] for k in ("ref_only_win","sensor_only_win","both_win","both_loss")],[1,1,1,1])
        self.assertEqual(data["common_ref_n"],4)
        self.assertEqual(data["common_ref_miss"],1)
        self.assertEqual(data["conflict_n"],2)
        empty=changes(ref,None,pred,base,masks(ref,None,None,None))
        for r in (3,7):
            empty.update({f"object_r{r}_count":0,f"object_r{r}_hits":0})
        self.assertEqual(rates(empty)["common_sensor_ok10_pct"],"")

    def test_vote_partition(self):
        ref=np.full((5,5),2.)
        obj=np.zeros_like(ref,dtype=bool)
        obj[2,1:4]=True
        field=np.zeros_like(ref)
        field[2,1:3]=2.
        second=field.copy()
        second[2,1]=1.9
        votes=evidence(ref,obj,np.eye(3),np.eye(4),[field,second],[np.eye(4)]*2,np.eye(3))
        self.assertEqual(votes[obj].tolist(),[1,2,0])
        z=masks(ref,obj,None,votes)
        v=changes(ref,None,ref,ref,z)
        self.assertEqual(v["object_n"],3)
        self.assertEqual(v["ring_n"],22)
        self.assertEqual([v[k+"_n"] for k in ("unsupported","single","multiple")],[1]*3)
        with self.assertRaises(ValueError):
            evidence(ref,obj,np.eye(3),np.eye(4),[],[],np.eye(3))

    def test_force_sides_outside(self):
        ref=np.full((17,17),2.)
        ref[:,8]=1.
        obj=ref==1.
        ctx=triples(ref,3)
        self.assertEqual(masked_shape(ctx,ref,obj),(17,17))
        self.assertEqual(masked_shape(ctx,ref,np.ones_like(obj)),(0,0))
        self.assertEqual(masked_shape(ctx,np.ones_like(ref),obj),(17,0))


if __name__=="__main__":
    unittest.main()
