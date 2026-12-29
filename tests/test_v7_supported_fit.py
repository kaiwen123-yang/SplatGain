import unittest
import torch
from splatgain.v7_supported_fit import retained,requests


class Support(unittest.TestCase):
    def test_anchor(self):
        z=torch.tensor([1.,1.,1.,1.,1.])
        c=torch.zeros(5,3)
        a=z.clone()
        img=torch.cat([c,z[:,None]],-1)
        img[1,1]=.8
        img[2,3]+=.12
        a[3]=.45
        back=torch.arange(5)==4
        self.assertEqual(retained(img,a,z,c,back).tolist(),[True,False,False,False,False])

    def test_interval(self):
        v=torch.ones(4)
        rear=torch.tensor([True,False,True,False])
        answer=requests(v,torch.tensor([.95,.95,0.,0.]),v+1.,v+rear.float(),rear,~rear)
        self.assertTrue((answer[rear]<1.).all()and (answer[~rear]>=1.).all())
        self.assertGreater(float(answer[1]),2.8)
        self.assertLess(float(answer[0]),.055)
        self.assertAlmostEqual(float(answer[2]),.045,places=6)
        self.assertAlmostEqual(float(answer[3]),2.8,places=6)


if __name__=="__main__":
    unittest.main()
