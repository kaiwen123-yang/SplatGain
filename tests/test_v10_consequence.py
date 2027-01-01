import unittest
import torch

from splatgain.v10_consequence import selected,utility


class Consequence(unittest.TestCase):
    def test_bad_sides(self):
        a=torch.tensor([1.,.5,1.,0.,.5])
        b=torch.tensor([.5,1.,0.,1.,1.])
        z=torch.tensor([1.,1.,1.,1.,0.])
        score=utility(a,b,z)
        self.assertTrue(torch.equal(score.sign(),torch.tensor([-1.,1.,-1.,1.,0.])))
        self.assertLess(score[0]+score[1],0.)

    def test_sites(self):
        v=torch.tensor([[1.,2.],[1.,-2.],[-1.,-1.],[1.,1.],[0.,0.],[1.,2.]])
        changed=torch.tensor([True,True,True,True,True,False])
        bank=torch.arange(6)//3
        keep=selected(v,changed,bank,"dual")
        self.assertEqual(torch.where(keep)[0].tolist(),[0,3])
        swap=selected(v,changed,bank,"swap")
        for j in (0,1):
            self.assertEqual(int(keep[bank==j].sum()),int(swap[bank==j].sum()))
        self.assertFalse((swap&~changed).any())
        self.assertTrue(torch.equal(selected(v,changed,bank,"new")|
                                    selected(v,changed,bank,"old"),keep))
