import unittest
import torch
from splatgain.v7_halo import sites,combine,confidence
from splatgain.v7_halo_fit import additions
from splatgain.v7_compensate import options,decide
import numpy as np


class Growth(unittest.TestCase):
    def test_flank(self):
        volume=torch.zeros(1,24,32,16)
        z=volume[0]
        z[10,13,0]=1.
        z[10,10,0]=1.
        z[10,16,0]=1.
        z[10,10,1]=1.8
        z[10,16,1]=2.
        z[:,:,2]=6.
        z[:,:,3]=6.
        z[:,:,4]=.84
        z[:,:,7]=4.
        z[:,:,9]=4.
        z[:,:,10:16]=.7
        fg,bg,mask=combine(volume,torch.tensor([[[333]]]),torch.ones(1,1,1),torch.zeros(1,1,1))
        self.assertEqual(len(sites(volume,mask*fg,mask*bg,3)[0]),0)
        group=sites(volume,fg,bg,3,centers=mask)
        self.assertTrue(torch.equal(group[1],torch.tensor([[330,333,336]])))
        self.assertTrue(torch.equal(group[2],torch.tensor([[1.8,1.,2.]])))
        q=additions(group,volume,[100.,100.,16.,12.],np.eye(4)[None])
        self.assertEqual(len(q),3)
        self.assertTrue(torch.isfinite(q).all())
        empty=sites(volume,mask*fg,mask*bg,3)
        q=additions(empty,volume,[100.,100.,16.,12.],np.eye(4)[None])
        self.assertEqual(len(q),0)

    def test_off_grid(self):
        d=torch.zeros(1,20,20,16)
        d[...,2]=4.
        d[0,9,3,0]=1.
        d[0,9,1,0]=1.8
        d[0,9,7,0]=2.
        with torch.no_grad():
            a,b=confidence(d,"geometric")
            self.assertEqual(len(sites(d,a,b,3)[0]),0)
            # The off-axis search must not wrap across the image.
            self.assertEqual(len(sites(d,a,b,3,method="flex")[0]),0)
            d=d.roll(3,2)
            a,b=confidence(d,"geometric")
            selected=sites(d,a,b,3,method="flex")
            self.assertTrue(torch.equal(selected[1],torch.tensor([[184,186,190]])))

    def test_competing_interventions(self):
        peaks=torch.tensor([200,150,200,150,0],dtype=torch.uint8)
        low,high=options(peaks)
        x=torch.zeros(2,2,5,18)
        x[0,:,0,[0,10,15,16]]=1.
        x[1,:,1,[0,8,14,16]]=1.
        x[0,0,2,[0,10,15,16]]=1.
        y=decide(peaks,torch.stack([low,high]),x)
        self.assertEqual(y["reliable"].tolist(),[88,205,200,150,0])
        self.assertEqual(int(y["raise_only"][0]),200)
        self.assertEqual(int(y["lower_only"][1]),150)
        self.assertNotEqual(int(y["merged"][2]),200)


if __name__=="__main__":
    unittest.main()
