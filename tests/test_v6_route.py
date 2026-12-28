import unittest
from unittest.mock import patch
import torch
from splatgain.v6_route import order,profile_loss,RouteUpdate
from splatgain.v6_relation import RelationUpdate


class Route(unittest.TestCase):
    def test_permutation(self):
        g=torch.Generator().manual_seed(7)
        b={"xyz":torch.randn(12,256,4,3,generator=g),
           "active":torch.rand(12,256,4,generator=g)>.2}
        p=order(b)
        self.assertEqual(len(p.unique()),3072)
        visible=b["active"][:,:,1].flatten()[p].long()
        self.assertTrue((visible[1:]<=visible[:-1]).all())
        self.assertEqual(((1543*p+97)%len(p)).unique().numel(),len(p))
        # Two spatially coincident observations in disjoint cameras become neighbours.
        b["xyz"][0,0]=b["xyz"][11,0]
        b["active"][[0,11],0]=True
        idx=order(b).argsort()
        self.assertEqual(int(idx[11*256]-idx[0]),1)

    def test_profile(self):
        z=torch.full((1,21,21),2.)
        z[:,10,10]=1.
        valid=torch.ones_like(z,dtype=torch.bool)
        base=profile_loss(z,z,z*0+1.,valid)
        wrong=z.clone()
        wrong[0,10,13]=1.
        wrong.requires_grad_(True)
        loss=profile_loss(z,wrong,z*0+1.,valid)
        self.assertGreater(float(loss.detach()),float(base))
        loss.backward()
        self.assertTrue(torch.isfinite(wrong.grad).all())
        self.assertLess(float(wrong.grad[0,10,13]),0)
        self.assertEqual(float(profile_loss(z,wrong.detach(),z*0,~valid)),0.)

    def test_scale(self):
        x=torch.tensor(4.)
        u=torch.tensor(6.)
        with patch("splatgain.v6_relation.write",side_effect=lambda b,r,x,u,a,s:(x,u)):
            self.assertEqual(RelationUpdate.finish(None,None,None,x,u,None,"on"),(1.,3.))
        with patch("splatgain.v6_route.write",side_effect=lambda b,r,x,u,a,s:(x,u)):
            dummy=type("Single",(),{"double_damping":False})()
            self.assertEqual(RouteUpdate.finish(dummy,None,None,x,u,None,"on"),(4.,6.))
