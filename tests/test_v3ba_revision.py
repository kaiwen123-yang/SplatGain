import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipUnless(torch,"requires PyTorch")
class ResponseLayer(unittest.TestCase):
    def setUp(self):
        from splatgain.v3ba_revision import Revision,supervision,decide
        self.Revision,self.loss,self.decide=Revision,supervision,decide
        torch.manual_seed(107)
        torch.set_num_threads(1)
        self.net=Revision("joint",24,3)
        self.x=torch.randn(5,384,55)
        self.s=-torch.rand(5,384,4)
        self.w=torch.rand(384).softmax(0)
        self.obs=dict(coverage=self.w,target=torch.rand(5,384,4),displacement=torch.rand(5)*.06)

    def test_pose_permutation(self):
        p=self.net(self.x,self.s,self.w)[0]
        ix=[4,2,3,0,1]
        q=self.net(self.x[ix],self.s[ix],self.w)[0]
        torch.testing.assert_close(q.pose,p.pose[ix],atol=2.e-5,rtol=2.e-5)
        torch.testing.assert_close(q.local,p.local[ix],atol=2.e-5,rtol=2.e-5)
        torch.testing.assert_close(q.mixed,p.mixed,atol=2.e-5,rtol=2.e-5)

    def test_same_parameter_controls_and_gradient(self):
        p=self.net(self.x,self.s,self.w)[0]
        for k,s in (("uniform","flat"),("outside","mute")):
            peer=self.Revision(k,24,3)
            peer.load_state_dict(self.net.state_dict())
            a=peer(self.x,self.s,self.w)[0]
            b=self.net(self.x,self.s,self.w,switch=s)[0]
            torch.testing.assert_close(a.local,b.local)
            self.assertGreater(float((a.mixed-p.mixed).detach().norm()),.001)
        l,h,c=self.loss(p,self.obs)
        l.backward()
        for grad in (self.net.input[0].weight.grad,self.net.heads[0][1].weight.grad,self.net.back[0].weight.grad):
            self.assertTrue(torch.isfinite(grad).all() and grad.norm()>0.)

    def test_unobserved_never_deletes(self):
        self.w[:50]=0.
        p=self.net(self.x,self.s,self.w)[0]
        h,act=self.decide(p,self.w)
        self.assertTrue((act[:50]==1).all())
        self.assertEqual(h,p.pose.argmax())
