import unittest
import numpy as np
import torch
from splatgain.v7_effectbank import bank,measure,encoded,normalized,target
from splatgain.v7_consequence import Forecast
from experiments.v7_consequence import target_loss
from experiments.v7_future import tensors,context


class Consequence(unittest.TestCase):
    def test_evaluation_exclusion(self):
        for f in (tensors,context):
            with self.assertRaises(ValueError):
                f("hallway_bluecable","real")

    def test_action_order_and_missingness(self):
        torch.manual_seed(544)
        mask=torch.rand(8,45,4)>.7
        x=torch.randn(8,45,4,73)
        z=torch.randn(8,45,128)
        panel=Forecast(128)
        pred,answer=panel.evaluate(z,panel.encode(x),mask,False)
        self.assertEqual(pred.shape,(8,45,4,11))
        self.assertEqual(answer.shape,(8,45,16))
        data=torch.rand(8,45,4,18)
        y=encoded(target(data))
        self.assertEqual(normalized(data).shape,(8,45,4,36))
        value,rank,visible=target_loss(pred,mask,y)
        value.backward()
        self.assertTrue(value>0.)
        self.assertTrue(panel.summary[-1].weight.grad.isfinite().all())
        with torch.no_grad():
            blank,extra=panel.evaluate(z,panel.encode(x),mask&False,True)
            self.assertTrue(blank.isfinite().all()and extra.isfinite().all())
            self.assertEqual(float(target_loss(blank,mask&False,y)[0]),0.)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA only")
    def test_single_proposer_not_evidence(self):
        from experiments.v7_map import setup
        setup()
        device="cuda"
        rgb=torch.full((2,8,8,3),155,dtype=torch.uint8,device=device)
        g=torch.zeros((1,14),device=device)
        g[0,2]=2.
        g[0,3]=1.
        g[0,7:10]=.1
        g[0,10]=.80
        g[0,11:]=.1
        d=torch.ones(2,8,8,device=device)
        poses=np.tile(np.eye(4),(2,1,1))
        k=[8.,8.,4.,4.]
        ids=torch.zeros((2,1),device=device,dtype=torch.long)
        mask=ids==0
        b=dict(px=ids+36,id=ids,match=mask,measured=d[:,:1,0],
              available=mask[...,None].expand(-1,-1,6),proposal=g.new_zeros(2,1,14))
        info=bank(g,b,rgb,poses,k)
        first=measure(info,k,poses[:1],d[:1],rgb[:1])
        other=measure(info,k,poses[1:],d[1:],rgb[1:],begin=1)
        independent=measure(info,k,poses[:1],d[:1],rgb[:1],independent=True)
        self.assertTrue((first[0,0,2]==0.).all())
        self.assertTrue((other[1,0,2]==0.).all())
        self.assertTrue(first[1,0,2,16]>0.)
        self.assertTrue((independent[:,0,2,16]>0.).all())
        torch.testing.assert_close(independent[0,0,2],other[0,0,2],rtol=.00001,atol=.00002)
        self.assertTrue((first[...,3,:]==0).all())


if __name__=="__main__":
    unittest.main()
