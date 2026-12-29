"""Camera-deleted exchange and deterministic tile coverage checks."""
import unittest
import numpy as np
import torch
from splatgain.v7_ownership import exchange
from splatgain.v7_windows import tile_ids


class Exchange(unittest.TestCase):
    def test_no_same_camera_keys(self):
        gen=torch.Generator().manual_seed(91)
        q,k,v=[torch.randn(4,8,2,3,generator=gen,requires_grad=True)for i in range(3)]
        ids=torch.tensor([[1,1,1,2,2,3,6,4],[1,2,1,3,2,4,1,1],[2,3,4,5,1,1,3,2],[1,1,3,1,2,4,5,3]])
        mask=torch.ones_like(ids,dtype=torch.bool)
        mask[1,2:]=False
        # A query with no evidence in any other camera should not see a message.
        for pool in (False,True):
            msg,total=exchange(q,k,v,ids,mask,pool)
            self.assertAlmostEqual(float(total[0,0]),3.)
            self.assertAlmostEqual(float(total[0,6]),0.)
            self.assertTrue((msg[0,6]==0.).all())
            d,=torch.autograd.grad(msg[0,0].sum(),v,retain_graph=True)
            self.assertLess(float(d[0].abs().max()),1.e-6)
            self.assertTrue((d[1:,0].abs().sum()>0))
            self.assertLess(float(d[1,2:].abs().max()),1.e-6)
            self.assertEqual(msg[1,4].abs().max(),0)
            # Repeating the only valid atom in another camera does not increase its weight.
            vc=v.detach().clone()
            kc=k.detach().clone()
            qc=q.detach().clone()
            vc[1,2]=vc[1,0];kc[1,2]=kc[1,0];qc[1,2]=qc[1,0]
            copy=mask.clone()
            copy[1,2]=True
            z,count=exchange(qc,kc,vc,ids,copy,pool)
            torch.testing.assert_close(z[0,0],msg[0,0],rtol=1.e-5,atol=1.e-6)
            torch.testing.assert_close(total[0,0],count[0,0])

    def test_tiles_are_disjoint_and_unlabelled(self):
        gen=torch.Generator().manual_seed(794)
        z=torch.rand(7,112,144,generator=gen)+.4
        obs=torch.rand(7,112,144,14,generator=gen)
        T=np.stack([np.eye(4)]*7)
        T[:,0,3]=np.arange(7)*.03
        idx=tile_ids(obs,z,[115.,115.,72.,56.],T,windows=16)
        self.assertEqual(idx.shape,(7,4096))
        for m in idx:
            self.assertEqual(len(m.unique()),4096)
            self.assertTrue((((m%144)>=4)&((m%144)<140)&(m//144>=4)&(m//144<108)).all())
            blocks=m.view(-1,16,16)
            self.assertTrue((blocks[:,1:]-blocks[:,:-1]==144).all())
            self.assertTrue((blocks[:,:,1:]-blocks[:,:,:-1]==1).all())


if __name__=="__main__":
    unittest.main()
