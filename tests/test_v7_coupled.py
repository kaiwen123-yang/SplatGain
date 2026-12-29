import unittest
import torch
from splatgain.v7_coupled import partners,pool,blend,select


class Couple(unittest.TestCase):
    def test_two_ends(self):
        x=torch.tensor([194,120,64,0,0,0],dtype=torch.uint8)
        y=torch.tensor([0,130,0,83,255,95],dtype=torch.uint8)
        i,j=partners(x,y,torch.tensor([True,False,True]))
        self.assertEqual(i.tolist(),[0,2])
        self.assertEqual(j.tolist(),[3,4])
        a=torch.rand(6,16)
        b=pool(a,(i,j))
        self.assertTrue(torch.equal(b[i],a[i]+a[j]))
        self.assertTrue(torch.equal(b[i],b[j]))
        for law in ("optical","linear"):
            for v,z in ((0,x),(256,y)):
                value=blend(x,y,torch.full_like(x,v,dtype=torch.int32),(i,j),law)
                self.assertTrue(torch.equal(z,value))
        z=select(x,y,(i,j),a,"noshift")
        self.assertTrue(torch.equal(z[i],x[i])and not z[j].any())
        self.assertEqual(z[5],95)

    def test_same_peak(self):
        start=torch.tensor([194,0],dtype=torch.uint8)
        end=start.flip(0)
        t=torch.tensor([128,128])
        ids=partners(start,end,torch.ones(1,dtype=torch.bool))
        optical=blend(start,end,t,ids,"optical")
        linear=blend(start,end,t,ids,"linear")
        expected=(1.-start.float()/255.).prod()
        actual=(1.-optical.float()/255.).prod()
        naive=(1.-linear.float()/255.).prod()
        self.assertLess(float(abs(actual-expected)),.004)
        self.assertGreater(float(abs(naive-expected)),.05)


if __name__=="__main__":
    unittest.main()
