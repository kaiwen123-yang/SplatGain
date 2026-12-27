from itertools import product
import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch,"requires PyTorch")
class SharedCamera(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1903)
        from splatgain.v3ba_marginal import eliminate,condition,assemble_actions
        self.solve=eliminate
        self.select=assemble_actions
        self.check=condition

    def test_sum_all_camera_and_surface_configurations(self):
        z=torch.randn(5,4,4,dtype=torch.double)
        b=torch.randn(5,dtype=z.dtype)
        w=torch.tensor([0.,.25,1.,2.5],dtype=z.dtype)
        p=self.solve(z,b,w)
        camera=torch.zeros_like(b)
        joint=torch.zeros_like(z)
        assignment={}
        total=z.exp().sum(2)
        for actions in product(range(4),repeat=4):
            state=z[:,torch.arange(4),torch.tensor(actions)].exp().prod(-1)
            prob=b.exp()*state*total.pow(w[None,:]-1.).prod(-1)
            camera+=prob
            joint[:,torch.arange(4),torch.tensor(actions)]+=prob[:,None]
            assignment[actions]=prob.sum()
        norm=camera.sum()
        torch.testing.assert_close(p.pose.exp(),camera/norm,rtol=1.e-12,atol=1.e-12)
        torch.testing.assert_close(p.mixed.exp(),joint.sum(0)/norm,rtol=1.e-12,atol=1.e-12)
        torch.testing.assert_close(p.log_partition.exp(),norm)
        for a,v in assignment.items():
            torch.testing.assert_close(self.check(z,b,w,torch.tensor(a)).exp(),v/norm)
        choice,action=self.select(p)
        self.assertEqual(int(choice),int(camera.argmax()))
        torch.testing.assert_close(action,joint[choice].argmax(-1))

    def test_message_excludes_its_own_observation_and_has_gradients(self):
        z=torch.randn(3,6,4,dtype=torch.double,requires_grad=True)
        b=torch.randn(3,dtype=z.dtype)
        w=torch.rand(6,dtype=z.dtype)
        p=self.solve(z,b,w,floor=.12)
        g,=torch.autograd.grad(p.other_pose[0,2],z)
        self.assertLess(float(g[:,2].abs().max()),1.e-13)
        self.assertGreater(float(g[:,0].abs().max()),1.e-5)
        shifted=z.detach().clone()
        shifted[0,2]+=99.
        changed=self.solve(shifted,b,w,floor=.12)
        torch.testing.assert_close(changed.other_pose[:,2],p.other_pose[:,2])
        f=lambda t:self.solve(t,b,w,floor=.12).mixed.exp().square().sum()
        self.assertTrue(torch.autograd.gradcheck(f,(z,),eps=1.e-5,atol=1.e-7))

    def test_correlated_copies_and_permutation(self):
        z=torch.randn(2,5,16,4,dtype=torch.double)
        b=torch.randn(2,5,dtype=z.dtype)
        w=torch.rand(2,16,dtype=z.dtype)
        p=self.solve(z,b,w)
        q=self.solve(z.repeat_interleave(3,-2),b,w.repeat_interleave(3,-1)/3.)
        torch.testing.assert_close(p.pose,q.pose)
        torch.testing.assert_close(p.mixed,q.mixed[:,::3])
        idx=[3,2,0,4,1]
        r=self.solve(z[:,idx],b[:,idx],w)
        torch.testing.assert_close(r.pose,p.pose[:,idx])
        torch.testing.assert_close(r.mixed,p.mixed)
        for a,c in zip(self.select(p),self.select(q),strict=True):
            torch.testing.assert_close(a,c if c.ndim==1 else c[:,::3])

    def test_zero_sites_disallowed_actions_and_empty_evidence(self):
        x=torch.zeros(4,3,4)
        x[:,1,2:]=-torch.inf
        p=self.solve(x,torch.tensor([1.,2.,3.,4.]),torch.zeros(3))
        self.assertEqual(int(self.select(p)[0]),3)
        self.assertEqual(float(p.mixed[1,2].exp()),0.)
        with self.assertRaises(ValueError):
            self.solve(x,torch.zeros(4),-torch.ones(3))
        x[0,1,:]=-torch.inf
        with self.assertRaises(ValueError):
            self.solve(x,torch.zeros(4),torch.zeros(3))
