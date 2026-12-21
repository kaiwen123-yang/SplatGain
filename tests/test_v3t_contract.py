"""Independent contracts using actual identities, without fitting on scored queries."""
from pathlib import Path
import os
from unittest.mock import patch
import unittest,torch
# Import the dataset-free helpers without requiring a private run directory.
with patch.dict(os.environ,{k:os.getenv(k,".") for k in ("DATA","COR","BASE","VR","VQ","VS","VP","OLD","LAST","PREV","PRIOR","V3O")}):
    from experiments.v3t_train import threshold
    from experiments.v3t_forks import region_delta
    from experiments.v3t_stream import family
import numpy as np

class Limits(unittest.TestCase):
    def test_all_declines(self):
        scores=torch.tensor([[0.,1.,2.]]*9)
        mask=torch.ones_like(scores,dtype=torch.bool)
        true=torch.tensor([[0.,1.,-1.]]*9)
        tau,idx,v=threshold(scores,mask,true)
        self.assertFalse(idx.any())
        self.assertEqual(v,0)
        mask[:,2]=False
        tau,idx,v=threshold(scores,mask,true)
        self.assertTrue((idx==1).all())
        self.assertEqual(v,1)
        self.assertLess(tau,1)
    def test_both_regions(self):
        a=np.array([False,True,False,True],bool)
        b=~a
        e=np.array([True,False,False,False],bool)
        q=region_delta((a,a,e),(b,b.astype(float),e))
        self.assertTrue(torch.equal(q[:,:2],torch.tensor([[1.,0.],[1.,2.]],dtype=q.dtype)))
        with self.assertRaises(AssertionError):region_delta((a,a,e),(b,b,~e))
    def test_same_weights(self):
        for z in ('selective','open','force','frequency'):self.assertEqual(family(z),'selective')
        self.assertEqual(family('pool'),'pool')
if __name__=='__main__':unittest.main()
