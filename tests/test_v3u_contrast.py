import unittest
import torch
from splatgain.v3u_contrast import LINKS,contrasts,robust_loss

class Contrast(unittest.TestCase):
    def test_one_bit_pairs(self):
        self.assertEqual(len(set(LINKS)),12)
        for x,y in LINKS:self.assertIn(x^y,(1,2,4))
        v=torch.arange(8)[None,:]
        self.assertEqual(contrasts(v).tolist(),[[1]*4+[2]*4+[4]*4])
        self.assertTrue(torch.equal(contrasts(v+17),contrasts(v)))

    def test_two_followers(self):
        y=torch.zeros(2,2,8,2,2,5)
        y[...,3]=100
        y[:,0,2,:,1,0]=2
        y[:,1,2,:,1,1]=1
        permitted=torch.ones((2,8),dtype=torch.bool)
        output=(torch.ones((2,8,2,2,2),requires_grad=True),torch.ones((2,8,2,2),requires_grad=True))
        loss=robust_loss(output,y,permitted,'joint')
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(torch.isfinite(t.grad).all() for t in output))
