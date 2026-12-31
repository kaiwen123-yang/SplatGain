"""Synthetic visibility, conditional priors, physical shape and self-exclusion."""
import unittest
import numpy as np
import torch
from splatgain.v9_strips import nominate,other_views,assemble,marginal,witnesses,rotation,JITTER


class SectionTests(unittest.TestCase):
    def setup_scene(self):
        depth=torch.full((12,48,160),2.,dtype=torch.float32)
        depth[:,:,79:81]=1.
        rgb=torch.full((12,48,160,3),120,dtype=torch.uint8)
        t=torch.eye(4)[None].repeat(12,1,1)
        k=(130.,130.,79.5,23.5)
        p=nominate(depth,rgb)
        return t,k,depth,rgb,p

    def test_pixel_interval(self):
        t,k,z,c,p=self.setup_scene()
        ids=torch.where(p["angle"]==0)[0]
        self.assertGreater(len(ids),10)
        g=assemble(p,t,k,ids,torch.zeros(len(t),dtype=torch.long))
        x=g[:,1,0]/g[:,1,2]*k[0]+k[2]
        torch.testing.assert_close(x,torch.full_like(x,79.5))
        # At the estimated edge the continuous antialiased peak is 0.5.
        v=(g[:,1,7]*k[0]).square()+.09
        a=g[:,1,10]*torch.exp(-.5/v)
        torch.testing.assert_close(a,torch.full_like(a,.5))
        self.assertTrue((g[:,[0,2],2]==2.).all())
        self.assertTrue((g[:,1,2]==1.).all())

    def test_visibility_and_source(self):
        t,k,z,c,p=self.setup_scene()
        labels=torch.arange(len(t))%2
        views=other_views(t,labels)
        self.assertTrue((views!=torch.arange(len(t))[:,None]).all())
        stats=witnesses(t,k,z,labels,p)
        self.assertTrue((stats[:,0,:2]>3.99).all())
        self.assertTrue((stats[:,0,3]==0).all())
        rots=rotation(k)
        np.testing.assert_allclose(np.linalg.det(rots),1.,atol=1.e-12)

    def test_leave_tile_out(self):
        t,k,z,c,p=self.setup_scene()
        labels=torch.arange(len(t))%2
        stats=witnesses(t,k,z,labels,p)
        a,_,before=marginal(stats,p,k,160,48,len(t))
        altered=stats.clone()
        altered[0,1,0]=100.
        _,_,after=marginal(altered,p,k,160,48,len(t))
        torch.testing.assert_close(before[0],after[0],atol=1.e-5,rtol=1.e-5)
        self.assertTrue(((a>=0.)&(a<=1.)).all())
        self.assertEqual(before.shape[1],len(JITTER))

    def test_unknown_has_no_witness(self):
        t,k,z,c,p=self.setup_scene()
        stats=witnesses(t,k,z*0.,torch.arange(len(t))%2,p)
        self.assertFalse(bool(stats.any()))
        with self.assertRaises(ValueError):
            nominate(z*0.,c)
