import itertools
import unittest
import torch
from splatgain.v7_factorial import mismatch,decompose,label


class Factorial(unittest.TestCase):
    def test_shapley(self):
        generator=torch.Generator().manual_seed(72893)
        c=torch.rand(7,15,8,dtype=torch.float64,generator=generator)
        effect,terms=decompose(c)
        v=torch.zeros_like(effect)
        for order in itertools.permutations(range(3)):
            s=0
            for j in order:
                t=s|(1<<j)
                v[...,j]+=(c[...,s]-c[...,t])/6.
                s=t
        torch.testing.assert_close(v,effect)
        torch.testing.assert_close(terms.sum(-1),c[...,0]-c[...,7])
        torch.testing.assert_close(effect.sum(-1),c[...,0]-c[...,7])
        self.assertTrue((effect<0).any())

    def test_ties_and_null(self):
        synthetic=torch.zeros(5,8,5)
        synthetic[...,3:]=1.
        synthetic[0,:,3]=1.+.04*(1-torch.arange(8)%2)
        synthetic[1,:,4]=(torch.arange(8)//2)%2
        synthetic[2,:,3]=1.+.04*(1-torch.arange(8)//4)
        synthetic[3,[0,1,2,4,5,6],3]=1.09
        c=mismatch(synthetic)
        self.assertEqual(label(c).tolist(),[1,2,3,-1,0])
        with self.assertRaises(ValueError):
            decompose(c[:,:7])
        with self.assertRaises(ValueError):
            mismatch(synthetic[:,:,:3])

    def test_invisible_depth(self):
        pair=torch.zeros(3,8,5)
        pair[...,3]=torch.arange(8)
        self.assertTrue((mismatch(pair)==0).all())


if __name__=="__main__":
    unittest.main()
