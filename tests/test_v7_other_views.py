"""The other-view veto may differ for false fronts, observed surfaces, and new deposits."""
import unittest
import torch
from splatgain.v7_other_views import policies


class TestConfirmation(unittest.TestCase):
    def test_separate(self):
        before=torch.tensor([200,200,160,0,0],dtype=torch.uint8)
        after=torch.tensor([100,100,180,115,75],dtype=torch.uint8)
        first=after.clone()
        evidence=torch.zeros(2,2,5,18)
        evidence[:,0,:2,10]=5.
        evidence[:,1,:2,11]=5.
        evidence[:,:,:2,15]=6.
        evidence[:,:,2:,14]=5.
        evidence[:,:,:,16]=6.
        evidence[:,0,2:,8]=4.
        evidence[:,1,2:,9]=4.
        evidence[1,0,1,9]=1.
        evidence[1,0,4,11]=1.
        p=policies(evidence,before,after,first,3)
        self.assertEqual(p["positive_old"].tolist(),[False,False,True,False,False])
        self.assertEqual(p["positive_birth"].tolist(),[False,False,False,True,True])
        self.assertEqual(p["guard"].tolist(),[True,False,True,True,False])
        self.assertEqual(p["strict"].tolist(),[True,False,True,True,False])
        self.assertTrue(torch.equal(p["strict"],p["higher"]|p["lower"]))
        self.assertEqual(p["only_fill"].tolist(),[False,False,True,True,False])

    def test_no_evidence(self):
        x=torch.tensor([123,0],dtype=torch.uint8)
        y=torch.tensor([0,91],dtype=torch.uint8)
        q=torch.zeros(2,2,2,18)
        result=policies(q,x,y,x,1)
        self.assertTrue(all(not t.any()for t in result.values()))
        self.assertRaises(ValueError,policies,q,x,y,y+1,1)


if __name__=="__main__":
    unittest.main()
