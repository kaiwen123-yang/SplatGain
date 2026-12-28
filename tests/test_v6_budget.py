"""Direction, support under occlusion and hard protections."""
import unittest
import torch
from splatgain.v6_budget import accumulate,budget,decide


class Budget(unittest.TestCase):
    def test_orientation(self):
        g=torch.ones(3,14)
        s=torch.zeros(3,10)
        s[1,1:3]=5.
        s[1,6]=7.
        p=budget(g,s,"cut")
        self.assertLess(float(p[1,7]),.5)
        p[1,7]=1.
        torch.testing.assert_close(p,g)
        torch.testing.assert_close(budget(g,s,"fade")[:,:10],g[:,:10])
        for k in ("cut","fade","even","rotate"):
            torch.testing.assert_close(budget(g,s*0,k),g)

    def test_rollback(self):
        a=torch.ones(4,14)
        b=a.clone()*2
        u=torch.zeros(2,10)
        u[:,0]=torch.tensor([2.,10.])
        u[:,1:3]=5.
        v=torch.zeros(4,10)
        v[2:,0]=5.
        v[3,1]=3.
        out=decide(a[:2],b,u,v,"safe")
        torch.testing.assert_close(out[:3],torch.stack([b[0],a[1],b[2]]))
        self.assertEqual(out[3,10],0)
        torch.testing.assert_close(decide(a[:2],b,u,v,"keep")[:2],a[:2])

    @unittest.skipUnless(torch.cuda.is_available(),"needs CUDA")
    def test_occluded(self):
        import math
        d=torch.tensor([[2.]],device="cuda")
        K=d.new_tensor([[1.,0.,.5],[0.,1.,.5],[0.,0.,1.]])
        g=d.new_zeros(3,14)
        g[:,3]=g[:,7]=g[:,8]=g[:,9]=1.
        g[:,10]=.8
        m=dict(width=1,height=1,tile_size=16,depths=d.new_tensor([1.,2.,3.]),
               means2d=d.new_tensor([[1.5,.5],[.5,.5],[.5,.5]]),
               conics=d.new_tensor([[1.,0.,1.]]*3),isect_offsets=d.int().new_zeros(1),
               flatten_ids=torch.arange(3,device="cuda",dtype=torch.int32))
        sums=d.new_zeros(3,10)
        view=torch.eye(4,device="cuda")
        accumulate(g,m,view,K,d,sums)
        ref=d.new_zeros(3,10)
        fg=.8*math.exp(-.5)
        ref[0,1]=fg
        ref[0,2]=ref[0,6]=fg*fg*.8
        ref[0,8]=fg*fg*.8*.65**2
        ref[1,0]=.8
        ref[1,9]=.8*(1-fg)
        torch.testing.assert_close(sums,ref)
        accumulate(g,m,view,K,d*0,sums)
        torch.testing.assert_close(sums,ref)
        g[1,10]=0.
        accumulate(g,m,view,K,d,sums.zero_())
        self.assertEqual(float(sums[0,2]),0.)
