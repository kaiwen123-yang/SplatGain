"""Verify the alternative colour reduction and prepared high-resolution path against real data."""
import unittest
import os
import torch


@unittest.skipUnless(os.environ.get("SG_RUN")and torch.cuda.is_available(),"requires run inputs and CUDA")
class Runtime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.v7_map import setup,source
        from experiments.v7_fast import prepare
        from experiments.v7_trace import field
        setup()
        c,z,k,T,g=source("vista_new","direct")
        cls.data=(c,z,k,T,g)
        cls.pair=prepare(c,z)
        cls.g=torch.tensor(field("vista_new","twice"),device="cuda")

    def test_color(self):
        from splatgain.v7_rgb import correct
        from splatgain.v7_color import refit,rgb_delta
        c,z,k,T,old=self.data
        base=torch.tensor(old,device="cuda")
        expected=rgb_delta(refit(self.g,base,c,z,k,T,step=5),2.)
        actual=correct(self.g,base,k,T,self.pair)
        torch.testing.assert_close(actual,expected,atol=2.e-5,rtol=1.e-4)

    def test_identity(self):
        from splatgain.v6_section import sample
        c,z,k,T,_=self.data
        a,v=sample(c,z,k,T,confirm=2)
        b,w=sample(c,z,k,T,confirm=2,prepared=self.pair)
        torch.testing.assert_close(a,b,atol=1.e-6,rtol=1.e-6)
        self.assertTrue(((w*5000).round().cpu().numpy()==v).all())

    def test_prior_and_feedback(self):
        from experiments.v7_anchor import load,restore
        from experiments.v7_layered import propose
        from splatgain.v7_system import schur,precision
        b,_=load("vista_new")
        net,_=restore("joint",11)
        with torch.inference_mode():
            a=propose(net,b,"live")
            mute=propose(net,b,"mute")
            self.assertGreater(float((a["raw"]-mute["raw"]).norm()),.01)
            for v in net.extra_switches:
                assert torch.isfinite(propose(net,b,v)["field"]).all()
            outer,_=restore("outer",11)
            left=propose(outer,b,"live")
            right=propose(outer,b,"mute")
            torch.testing.assert_close(left["raw"],right["raw"])
            coeff=precision(b,a["raw"],b["J"].new_ones(*b["J"].shape[:-1],2))
            mu=a["mu"]
            x,uv,alternate=schur(b,coeff,prior=(mu,mu.new_full(mu.shape,1.e9)),leave=True)
            torch.testing.assert_close(x[1:],mu[1:],rtol=1.e-3,atol=2.e-4)
            self.assertFalse(x[0].any())
