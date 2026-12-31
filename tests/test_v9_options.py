"""Check counterfactual footprint, option identities and exclusion of its sources."""
import unittest
import torch
from splatgain.v9_options import compete,combine,neighbours,columns,statistics,HYP,DIM


class OptionTests(unittest.TestCase):
    def sample(self):
        t=torch.eye(4)[None].repeat(12,1,1)
        z=torch.full((12,20,24),2.)
        c=torch.zeros((*z.shape,3),dtype=torch.uint8)
        k=(40.,40.,12.,10.)
        g=torch.tensor([[0.,0.,1.,1.,0.,0.,0.,.006,.006,.002,.89,0.,0.,0.]])
        return t,k,z,c,g

    def test_pairing(self):
        _,_,_,_,g=self.sample()
        g=g.repeat(4,1)
        g[:,0]=torch.tensor([.001,.003,.013,.06])
        value=torch.tensor([.2,.7,.8,.6])
        cam=torch.tensor([0,1,2,3])
        group=torch.tensor([0,0,1,1])
        pair,avail,owner=compete(g,value,cam,group,8)
        self.assertEqual(pair.tolist(),[[1,2],[3,3]])
        self.assertEqual(owner.tolist(),[2,3])
        self.assertEqual(avail.tolist(),[[True,True],[False,True]])
        fused=combine(g[pair[:,0]],g[pair[:,1]])
        torch.testing.assert_close(fused[:,0],torch.tensor([.008,.06]))
        self.assertTrue(torch.equal(fused[:,3:7],g[pair[:,0],3:7]))

    def test_disjoint(self):
        t,_,_,_,_=self.sample()
        group=torch.arange(12)%2
        pair=torch.tensor([[0,1],[5,5],[4,9]])
        seen=neighbours(t,group,pair[:,1],pair)
        self.assertEqual(seen.shape,(3,8))
        self.assertFalse((seen[...,None]==pair[:,None]).any())
        self.assertEqual(group[seen].sum(1).tolist(),[4]*3)

    def test_clearing_and_blocking(self):
        t,k,z,c,g=self.sample()
        a=g[None]
        ids=torch.arange(6)[None]
        original=z.clone()
        _,q=columns(a,t[ids],k,ids,z,c,original)
        self.assertEqual(q[0,0,1:].tolist(),[6.,0.,6.,6.])
        self.assertAlmostEqual(float(q[0,0,0]),-1.95*6,places=5)
        z[:,10,12]=1.
        _,q=columns(a,t[ids],k,ids,z,c,original)
        self.assertEqual(q[0,0,1:].tolist(),[6.,6.,0.,0.])
        self.assertAlmostEqual(float(q[0,0,0]),6*1.32,places=5)
        original[:,10,12]=.75
        _,q=columns(a,t[ids],k,ids,z,c,original)
        self.assertFalse(q.any())

    def test_permutation_and_shape(self):
        t,k,z,c,g=self.sample()
        ids=torch.arange(8)[None]
        bank=g.reshape(1,1,1,14).repeat(1,HYP,3,1)
        bank[:,2,1,0]=.04
        a,b=statistics(bank,t,k,z,c,z,ids)
        self.assertEqual(a.shape,(1,HYP,3,DIM))
        self.assertTrue(torch.equal(a[:,0,0],a[:,-1,0]))
        r,s=statistics(bank,t,k,z,c,z,ids.flip(-1))
        torch.testing.assert_close(r,a)
        torch.testing.assert_close(s,b)


if __name__=="__main__":
    unittest.main()
