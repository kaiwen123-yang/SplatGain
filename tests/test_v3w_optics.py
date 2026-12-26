import unittest
import os
from unittest.mock import patch
import torch
import numpy as np
from splatgain.v3w_dense import pack

with patch.dict(os.environ,{k:os.environ.get(k,".") for k in ("BASE","DATA","VU","VR","VT","VP","OLD","VS","VQ","LAST","PREV","PRIOR","V3O","COR")}):
    from experiments.v3w_optics import optical_width, optical_mass
    from experiments.v3w_deploy import coverage, construct
    from experiments.v3w_learn import local_field


class OpticalTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_area_series(self):
        alpha = torch.tensor([.15,.4,.72,.83],dtype=torch.double)
        s = sum(alpha**k/(k*k) for k in range(1,240))
        torch.testing.assert_close(optical_mass(alpha),s,atol=.0001,rtol=0)
        w = optical_width(torch.full((7,),.72),torch.arange(1,8),2)
        self.assertTrue((w[1:]<=w[:-1]).all())

    def test_heldout_separation(self):
        T = torch.eye(4).repeat(11,1,1)
        K = torch.tensor([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
        z = torch.ones((11,120,160))*2.
        c = torch.ones((*z.shape,3))*.5
        obs = pack(z,c,T,K)
        x,_ = local_field(obs,6,None)
        z[7:] = 3.
        c[7:] = .2
        T[7:,0,3] += 1.
        y,_ = local_field(pack(z,c,T,K),6,None)
        torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_coverage_population(self):
        T = torch.eye(4).repeat(4,1,1)
        K = torch.tensor([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
        z = torch.ones((4,120,160))*1.6
        z[:,50:65] = 0.
        c = torch.ones((*z.shape,3))*.5
        scene = pack(z,c,T,K)
        s,ids = coverage(scene,batch=2)
        self.assertEqual(len(ids),len(ids.unique()))
        y,_ = construct(scene,None,s,batch=3)
        self.assertEqual(len(y),len(ids))
        self.assertTrue((y[:,7:10]>0).all())
