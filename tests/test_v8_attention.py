import unittest
import torch
from splatgain.v8_attention import variation,change,distribution
from splatgain.v8_schur import Attention


class TestBound(unittest.TestCase):
    def test_rows_and_equality_case(self):
        rng=torch.Generator().manual_seed(102)
        for n in (2,8,64):
            x=torch.randn(37,n,dtype=torch.double,generator=rng)
            a=torch.randn(37,n,dtype=torch.double,generator=rng)*7.
            gap,cap=variation(x,a)
            self.assertTrue((gap<=cap+1.e-12).all())
            zero,limit=variation(x,a[:,:1].expand_as(a))
            self.assertLess(float(zero.max()),1.e-12)
            self.assertFalse(limit.any())
        r=torch.tensor([.02,.25,2.,10.],dtype=torch.double)
        z=torch.stack([-r/2.,torch.zeros_like(r)],1)
        d,b=variation(z,-2.*z)
        torch.testing.assert_close(d,b)

    def test_permutation_preserves_extrema(self):
        x=torch.arange(45).reshape(3,3,5).float()
        self.assertIsNone(change(x,"none"))
        self.assertFalse(change(x,"zero").any())
        self.assertTrue(torch.equal(change(x,"shift").sort(-1).values,x.sort(-1).values))
        self.assertTrue(torch.equal(change(x,"sixteen"),16.*x))
        self.assertRaises(KeyError,change,x,"other")

    def test_kernel_at_zero_bias(self):
        block=Attention(48,3)
        x=torch.randn(2,16,48)
        a=distribution(block,x,torch.zeros(2,16,16))
        self.assertEqual(a["rows"],96)
        self.assertEqual(a["rows"],a["output_equal"])
        self.assertEqual(float(a["max_tv"]),0.)
        b=distribution(block,x,torch.randn(2,16,16))
        self.assertGreater(float(b["sum_delta2"]),0.)
        self.assertEqual(b["zero"],32)
