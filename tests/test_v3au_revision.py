import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "requires PyTorch")
class RayNetwork(unittest.TestCase):
    def setUp(self):
        from splatgain.v3ae_factors import Factors
        from splatgain.v3ah_choices import prepare
        from splatgain.v3au_rays import Packet
        from splatgain.v3au_revision import Revision
        torch.manual_seed(451)
        torch.set_num_threads(1)
        n = 3*192
        U = torch.randn(n*2,18)*.07
        factors = Factors(U.T@U,torch.randn(18),torch.ones(2*n),torch.randn(2*n),U)
        ok = torch.ones(2*n,dtype=torch.bool)
        ok[1] = False
        self.b = prepare(factors,ok)
        A = torch.rand(2*n,2,9).cumsum(1).neg().exp()
        r = torch.arange(n).repeat_interleave(2)
        j = torch.stack([torch.arange(n),torch.arange(n).roll(1)],1).flatten()
        self.packet = Packet(r,j,A,torch.ones(n),n,1)
        self.features = torch.randn((3,192,10))
        self.net = Revision(10,width=24,heads=3)

    def call(self,model=None,mode="none",hard=False):
        m = self.net if model is None else model
        return m(self.b,self.features,self.packet,switch=mode,hard=hard)

    def test_factorial_controls_and_mute_equivalence(self):
        from splatgain.v3au_revision import Revision
        for kind,switch in (("pose","frozen"),("ray","no_pose"),("external","mute")):
            m = Revision(10,kind=kind,width=24,heads=3)
            m.load_state_dict(self.net.state_dict())
            x,a,q = self.call(m)
            y,b,p = self.call(mode=switch)
            torch.testing.assert_close(x,y)
            torch.testing.assert_close(a,b)
            torch.testing.assert_close(q["scores"],p["scores"])

    def test_both_differentiable_messages_change_the_result(self):
        x,u,info = self.call()
        loss = x.square().sum()+u.square().sum()
        loss.backward()
        grad = self.net.message[0].weight.grad
        for block in (grad[:,20:29],grad[:,47:65],self.net.heads[0][-1].weight.grad):
            self.assertTrue(torch.isfinite(block).all() and block.norm()>1.e-8)
        for name in ("frozen","no_pose","wrong","no_price","mute"):
            _,v,_ = self.call(mode=name)
            self.assertGreater(float((v-u).detach().abs().max()),1.e-7)

    def test_score_correction_and_anchor(self):
        from splatgain.v3au_revision import PRICE
        from splatgain.v3ah_choices import options, camera
        self.net.eval()
        x,u,obs = self.call(hard=True)
        _,_,before = self.call(mode="no_price")
        states,valid = options(self.b)
        torch.testing.assert_close((obs["scores"]-before["scores"])[valid],(PRICE*obs["gain"])[valid])
        torch.testing.assert_close(x,camera(self.b,u))
        self.assertEqual(int(x[:6].count_nonzero()),0)
        self.assertEqual(float(u[0,1]),-.25)
        self.assertTrue(torch.equal(u,states[obs["scores"].argmax(1)]))
        self.net.train()
        with self.assertRaises(ValueError):
            self.call(hard=True)
