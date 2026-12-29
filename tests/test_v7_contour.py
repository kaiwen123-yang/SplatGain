import unittest
import torch
from splatgain.v7_contour import assign,policies,track


class Contour(unittest.TestCase):
    def test_mass(self):
        torch.manual_seed(11)
        g=torch.rand(60,14)
        g[:,10]=.02+.95*g[:,10]
        w=torch.rand(30)
        x=torch.cat([.5*(1.-w),.5*(1.+w)])
        mass=lambda q:q[:,10]*q[:,7]*q[:,8]
        q=assign(g,w,"area")
        torch.testing.assert_close(mass(q),mass(g)*x)
        full=assign(g,w*0.+1.,"thick")
        self.assertTrue((full[:30,10]==0.).all())
        self.assertTrue(torch.equal(full[30:],g[30:]))

    def test_coherence(self):
        t=torch.zeros(1000,6)
        t[40:90,1]=1.
        v=policies(t,t)
        self.assertEqual(v["local"].sum(),v["shuffled"].sum())
        self.assertEqual(int((v["local"]*v["shuffled"]).sum()),0)

    @unittest.skipUnless(torch.cuda.is_available(),"D57 CUDA required")
    def test_hidden(self):
        from experiments.v4_sources import preload
        from splatgain.v7_observe import render
        preload()
        g=torch.tensor([[0.,0.,1.+i*.1,1.,0.,0.,0.,.035,.04,.015,.9,.1,.45,.71]
                        for i in range(9)],device="cuda")
        K=g.new_tensor([[60.,0.,10.5],[0.,60.,10.5],[0.,0.,1.]])
        V=torch.eye(4,device=g.device)[None].repeat(2,1,1)
        _,_,meta=render(g,V,K,21,21)
        support=g.new_zeros(2,21,21,7)
        support[0,10,10]=g.new_tensor([1.15,2.,.7,0.,0.,1.45,2.])
        support[1,10,10]=g.new_tensor([2.,0.,0.,0.,0.,0.,2.])
        mass=track(meta,support)
        self.assertEqual(int((mass[0,:,0]>0.).sum()),2)
        self.assertEqual(int((mass[0,:,5]>0.).sum()),5)
        torch.testing.assert_close(mass[0,:,1],g.new_full((9,),2.30258509))
        torch.testing.assert_close(mass[1,:,0],mass[0,:,1])


if __name__=="__main__":
    unittest.main()
