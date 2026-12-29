"""Direct action ranking and protection tests on small analytically checkable examples."""
import unittest
import torch
from splatgain.v7_value import PointValue,output,value_loss,normalized_target
from splatgain.v7_risk import admit


class Value(unittest.TestCase):
    def example(self):
        ids=torch.tensor([[0,1,0,1]])
        b=dict(g=torch.zeros(2,14),eligible=torch.ones((1,4,2),dtype=torch.bool),id=ids,
             offer=torch.zeros(1,4,2,4,18),features=torch.zeros(1,4,42))
        t=torch.zeros(1,4,2,18)
        t[:,:,0,16]=.5
        t[:,:,1,16]=.5
        t[:,::2,0,0]=1.
        t[:,1::2,0,1]=1.
        t[:,::2,1,8]=1.
        t[:,1::2,1,9]=1.
        return b,t

    def test_gradients_and_no_supervision_on_unused_edits(self):
        b,t=self.example()
        b["eligible"][0,2,1]=False
        z=torch.zeros(1,4,2,7,requires_grad=True)
        value_loss(output(z,b["offer"].sum(-2)),b,t).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue((z.grad[0,::2,0,0]<0.).all())
        self.assertTrue((z.grad[0,1::2,0,0]>0.).all())
        self.assertTrue((z.grad[0,2,1]==0).all())
        self.assertLess(float(z.grad[0,0,1,0]),0.)
        self.assertGreater(float(z.grad[0,1,1,0]),0.)
        q,c=normalized_target(t)
        self.assertAlmostEqual(float(q[0,0,0]),1/1.005,places=6)
        self.assertAlmostEqual(float(q[0,0,1]),.5/.505,places=6)
        self.assertAlmostEqual(float(c[0,1,1,5].sinh()/3),1.,places=6)

    def test_duplicate_old_votes_do_not_buy_weight(self):
        b,t=self.example()
        b["eligible"][...,1]=False
        a=torch.tensor([[[-1.,0.],[1.,0.],[-1.,0.],[1.,0.]]])
        reply=dict(quality=a,value=torch.zeros(1,4,2,6))
        full=value_loss(reply,b,t)
        b["eligible"][:,2,0]=False
        self.assertAlmostEqual(float(full),float(value_loss(reply,b,t)),places=6)

    def test_point_predictor_cannot_see_teachers(self):
        b,t=self.example()
        net=PointValue()
        self.assertEqual(sum(p.numel()for p in net.parameters()),103310)
        y=net(b)
        b["teach"]=t*100.
        b["target"]=None
        self.assertTrue(all(torch.equal(v,net(b)[k])for k,v in y.items()))

    def test_veto_and_rescue(self):
        n=4
        f=torch.zeros(7,14)
        f[:,10]=.55
        op=f[:,10].clone()
        op[:3]-=.1
        stats=torch.zeros(7,18)
        stats[:,16]=1.
        stats[:n,15]=1.
        stats[1,9]=1.
        stats[n:,14]=1.
        stats[-1,8]=1.
        stats[-2,16]=.001
        risk=torch.zeros(n,8)
        risk[2,6]=1.
        confidence=torch.ones(7)
        confidence[-1]=0.
        snapshot=f.clone()
        g,chosen=admit(f,op,n,stats,risk,confidence)
        self.assertEqual(chosen.tolist(),[True,False,False,False,True,False,True])
        self.assertEqual(len(g),n+2)
        self.assertAlmostEqual(float(g[0,10]),.45,places=6)
        self.assertTrue(torch.equal(f[1:n],g[1:n]))
        self.assertTrue(torch.equal(f,snapshot))
        _,liberal=admit(f,op,n,stats,risk,confidence,strict=False)
        self.assertEqual(liberal[:4].tolist(),[True,True,True,False])


if __name__=="__main__":
    unittest.main()
