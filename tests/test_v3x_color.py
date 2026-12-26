import unittest
import torch
from splatgain.v3x_color import robust,dense_step


class Majorization(unittest.TestCase):
    def test_diagonal_upper_bound(self):
        torch.manual_seed(39)
        W = torch.rand(80,18,dtype=torch.float64)
        W /= W.sum(1,keepdim=True)+.02
        W[:,-1] = 0
        quality = torch.rand(80,dtype=torch.float64)
        H = W.T@(quality[:,None]*W)
        D = torch.diag(W.T@quality)
        self.assertGreaterEqual(torch.linalg.eigvalsh(D-H).min(),-1.e-12)
        prior,rgb = torch.rand(2,18,3,dtype=torch.float64)
        obs = torch.rand(80,3,dtype=torch.float64)
        bg = (1.-W.sum(1,keepdim=True))*.05
        for scale in (None,.18):
            def loss(c):
                return (robust(W@c+bg-obs,scale)[0]*quality).sum()+.0125*(c-prior).square().sum()
            for _ in range(10):
                new = dense_step(W,prior,rgb,obs,quality,bg,scale)
                self.assertLessEqual(loss(new),loss(rgb)+1.e-12)
                torch.testing.assert_close(new[-1],prior[-1])
                self.assertTrue((new>=0.).all() and (new<=1.).all())
                rgb = new

    def test_recover_without_occlusion(self):
        torch.manual_seed(14)
        W = torch.eye(8,dtype=torch.float64)
        rgb,y = torch.rand(2,8,3,dtype=torch.float64)
        est = dense_step(W,rgb,rgb,y,torch.ones(8,dtype=torch.float64),0.,None,1.e-10)
        torch.testing.assert_close(est,y,atol=1.e-9,rtol=0.)
