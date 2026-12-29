import unittest
import torch
from splatgain.v7_renew import weight,MODES,revise


class Renewal(unittest.TestCase):
    def test_shuffled_control(self):
        torch.manual_seed(719)
        n=211
        part=torch.tensor([0]*n+[1]*80+[2]*22+[3]*9+[4]*68)
        obs=torch.rand(len(part),2,12)
        ref=weight(obs,n,part,"split")
        alt=weight(obs,n,part,"permuted")
        for j in range(5):
            q=part==j
            torch.testing.assert_close(ref[q].sort().values,alt[q].sort().values)
        for mode in MODES:
            f=weight(obs,n,part,mode)
            self.assertTrue(torch.isfinite(f).all() and f.min()>=0. and f.max()<=1.)
        torch.testing.assert_close(weight(obs,n,part,"raw"),torch.ones_like(ref))

    def test_single_site_identity(self):
        a=torch.rand(25,14)
        a[:,3:7]=torch.tensor([1.,0.,0.,0.])
        b=torch.rand(92,14)
        b[:,3:7]=a[0,3:7]
        x=revise(a,b,torch.zeros(len(b)),"newonly")
        torch.testing.assert_close(x[:len(a),:11],a[:,:11])
        torch.testing.assert_close(x[:len(a),11:],b[:len(a),11:])
        self.assertTrue((x[len(a):,10]==0).all())
        y=revise(a,b,torch.ones(len(b)),"raw")
        torch.testing.assert_close(y,b)
        with self.assertRaises(ValueError):
            revise(a,b,torch.ones(len(a)),"raw")

    def test_background_contradiction(self):
        part=torch.tensor([0,1,1,1])
        v=torch.zeros(len(part),2,12)
        v[:,:,:3]=4.
        v[...,6]=4.
        v[2,1,2:]=0.
        v[2,1,5]=4.
        v[2,1,9]=4.
        f=weight(v,1,part,"posterior")
        self.assertTrue(f[2]==0 and f[1]>.5 and f[3]==f[1])


if __name__=="__main__":
    unittest.main()
