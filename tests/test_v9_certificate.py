import unittest
import torch
from splatgain.v9_partition import partition
from splatgain.v9_certificate import keep,response


class Certificate(unittest.TestCase):
    def test_all_random_interior_changes(self):
        torch.manual_seed(48)
        u=torch.randn(32,12,9,3,dtype=torch.double)
        v=torch.ones(32,12,3,dtype=torch.bool)
        v[:,9:]=False
        live=v.any(-1)
        initial=partition(u,v)
        endpoint=partition(u+.01*torch.randn_like(u),v)
        camera,fixed,physical,allowed,e=keep(initial.logits,endpoint.logits,live)
        self.assertGreater(int(physical.sum()),50)
        def actions(result):
            m=result.logits.clone()
            m[...,1:]-=.08
            h=result.camera.argmax(1)
            return h,m.argmax(-1).gather(2,h[:,None,None].expand(-1,m.shape[1],1)).squeeze(-1)
        before,a=actions(initial)
        for _ in range(20):
            q=partition(u+(2.*torch.rand_like(u)-1.)*e[...,None],v)
            after,b=actions(q)
            self.assertTrue(allowed.gather(1,after[:,None]).all())
            self.assertTrue((~fixed|(a==b)).all())
            self.assertFalse((physical&((a!=b)|((a>1)&(after!=before)[:,None]))).any())
        self.assertTrue((physical<=fixed).all())

    def test_no_camera_information(self):
        q=partition(torch.zeros(2,7,9,3),torch.ones(2,7,3,dtype=torch.bool))
        var,spread,off,bound=response(q.probability,q.camera,torch.ones(2,7,dtype=torch.bool))
        self.assertFalse(spread.any())
        self.assertLess(float(off.abs().max()),1.e-15)

    def test_shared_camera(self):
        torch.manual_seed(1)
        q=partition(torch.randn(3,22,9,3,dtype=torch.double),torch.ones(3,22,3,dtype=torch.bool))
        var,span,off,bound=response(q.probability,q.camera,torch.ones(3,22,dtype=torch.bool))
        torch.testing.assert_close(off+torch.diag_embed(var),q.derivative,atol=1.e-12,rtol=0.)
        self.assertTrue((var<=bound+1.e-12).all())


if __name__=="__main__":
    unittest.main()
