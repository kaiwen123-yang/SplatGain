import unittest
import torch
from splatgain.v9_observation import neighbours,visibility,profile_hit,classify,STATES


class WitnessTests(unittest.TestCase):
    def setUp(self):
        self.grid=(5,9)
        self.k=(6.,6.,4.,2.)
        self.poses=torch.eye(4,dtype=torch.double).expand(4,4,4).clone()
        self.z=torch.full((4,*self.grid),1.5,dtype=torch.double)
        self.z[:,2,4]=1.
        self.labels=torch.tensor([0,1,0,1])
        self.triple=(torch.tensor([[19,22,25],[19,22,25]]),torch.tensor([0,0]),1,
                     torch.tensor([[1.5,1.,1.5],[1.5,1.,1.5]],dtype=torch.double))

    def state(self):
        group=classify(self.triple,self.k,self.grid,self.poses,self.z,self.labels)
        self.assertEqual(len(group),1)
        return STATES[int(group[0])]

    def test_repeated_centres_and_censoring(self):
        self.assertEqual(self.state(),"both_sets")
        self.z[1::2]=0
        self.assertEqual(self.state(),"repeated")
        self.z[2]=0
        self.assertEqual(self.state(),"one_view")
        self.z[0,2,7]=0
        self.z[3,2,7]=1.5
        self.assertEqual(self.state(),"across_views")
        self.z[3]=0
        self.assertEqual(self.state(),"centre_only")
        self.z[0]=0
        self.assertEqual(self.state(),"no_centre")
        self.assertEqual(int(classify(self.triple,self.k,self.grid,self.poses,self.z,self.labels,absent=True)[0]),0)

    def test_projection_and_truth(self):
        idx,_,_,d=self.triple
        correct=profile_hit(self.z[0],self.triple)
        self.assertTrue(bool(correct.all()))
        self.poses[:,0,3]=.5
        match=visibility(idx,d,self.k,self.grid,self.poses,self.z,self.labels)
        self.assertFalse(bool(match[0].any()))
        self.z[:,2,7]=1.
        self.assertTrue(bool(visibility(idx,d,self.k,self.grid,self.poses,self.z,self.labels)[0].all()))

    def test_distinct_support_and_tie_order(self):
        j=neighbours(self.poses[0],self.poses,self.labels,1)
        self.assertEqual(j.tolist(),[0,1])
        self.poses[0,0,3]=1.
        self.assertEqual(neighbours(self.poses[1],self.poses,self.labels,1).tolist(),[2,1])
        self.z[:,2,4]=1.06
        self.assertEqual(self.state(),"both_sets")
        x=classify(self.triple,self.k,self.grid,self.poses,self.z,self.labels,limit=.02)
        self.assertEqual(STATES[int(x[0])],"no_centre")
