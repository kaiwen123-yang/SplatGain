import unittest
import numpy as np
import torch
from splatgain.v3w_dense import pack
from splatgain.v3x_register import step,fit


class DenseGraph(unittest.TestCase):
    def test_relative_sign(self):
        edges = np.array([[0,1],[0,2],[1,2]])
        x = np.random.default_rng(129).normal(size=(3,6))
        x[0] = 0
        H = np.repeat(np.eye(6)[None],3,0)
        b = x[edges[:,0]]-x[edges[:,1]]
        np.testing.assert_allclose(step(edges,H,b,3,damping=0.),x,atol=1.e-10)

    def test_plane_depth(self):
        torch.set_num_threads(1)
        d = torch.ones(4,120,160)*1.6
        c = torch.ones(4,120,160,3)*.5
        T = torch.eye(4).repeat(4,1,1)
        T[:,2,3] = torch.tensor([0.,.025,.035,.04])
        K = torch.tensor([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
        solution,audit = fit(pack(d,c,T,K),[0,8,16,24],iterations=6)
        self.assertEqual(len(audit),6)
        self.assertTrue(np.allclose(solution[:,2,3],0.,atol=.0001))
        self.assertTrue(np.allclose(solution[0],np.eye(4)))
