import unittest
import numpy as np
import torch
from splatgain.v7_revisit import target,decide


class Revisit(unittest.TestCase):
    def test_address(self):
        x=np.array([50,100,70,0,0],dtype="u1")
        high=np.array([90,100,100,32,21],dtype="u1")
        old=np.array([38,180,60,0],dtype="u1")
        np.testing.assert_array_equal(target(x,high,old,3),[38,100,60,32,21])
        self.assertEqual(high[0],90)
        with self.assertRaises(ValueError):
            target(x,high,old,5)

    def test_evidence(self):
        x=torch.tensor([50,100,70,0,0],dtype=torch.uint8)
        y=torch.tensor([38,100,60,32,21],dtype=torch.uint8)
        q=torch.zeros(2,2,5,18)
        for j in (0,2):
            q[:,0,j,[0,6,10,15,16]]=1.
            q[:,1,j,[1,7,11,15,16]]=1.
        q[1,:,2]=0.
        q[:,0,3,[0,6,8,14,16]]=1.
        q[:,1,3,[1,7,9,14,16]]=1.
        a=decide(q,x,y,3)
        self.assertEqual(a["safe"].tolist(),[True,False,False,True,False])
        self.assertEqual(a["only_fix"].tolist(),[False,False,False,True,False])
        self.assertEqual(a["old"].tolist(),[True,False,False,False,False])
        self.assertEqual(a["safe"].sum(),a["swapped"].sum())


if __name__=="__main__":
    unittest.main()
