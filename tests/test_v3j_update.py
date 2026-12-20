import unittest
import torch
from splatgain.v3j_update import SurfaceUpdate,move,utility


class Edit(unittest.TestCase):
    def test_identity_and_soft_gradient_at_hard_removal(self):
        p=torch.zeros(4,15)
        p[:,2]=1
        p[:,3]=1
        p[:,14]=torch.tensor([2,1,2,1])
        y=torch.zeros(4,6)
        y[:,2]=1.1
        avail=p[:,14]>1
        T=torch.eye(4)
        a=torch.zeros(4,7,requires_grad=True)
        step=torch.zeros(6,requires_grad=True)
        x=move(p,y,T,avail,step,a)
        torch.testing.assert_close(x,p)
        x[:,2].sum().backward()
        self.assertAlmostEqual(step.grad[2].item(),.26,places=5)
        self.assertGreater(a.grad[0,0],0.)
        self.assertEqual(a.grad[1,0],0.)
        a=a.detach()
        a[:,0]=10.
        changed=move(p,y,T,avail,step,a,False)
        torch.testing.assert_close(changed[:,14],torch.ones(4))
        torch.testing.assert_close(changed[:,2],torch.tensor([1.1,1.,1.1,1.]))

    def test_symmetric_architecture_and_blocked_pose(self):
        for route in ('joint','local','fixed_pose'):
            torch.manual_seed(11)
            net=SurfaceUpdate(route,24,3,2)
            net.twist.bias.data.fill_(.8)
            step,action=net(torch.randn(6,38),torch.tensor([0,1,3,8,800,19199]))
            self.assertEqual(step.abs().sum()==0,route=='fixed_pose')
            self.assertEqual(action.shape,(6,7))
            if route=='joint':
                count=sum(v.numel() for v in net.parameters())
            self.assertEqual(sum(v.numel() for v in net.parameters()),count)

    def test_empty_map_does_not_avoid_penalty(self):
        rgb=torch.zeros(2,2,3)
        depth=torch.ones(2,2)
        pred=torch.cat([rgb,depth[...,None]],-1)
        hit=torch.ones(2,2,1)
        self.assertLess(utility(pred,hit,rgb,depth),utility(pred,hit*0,rgb,depth))
