import unittest
import torch
from splatgain.v8_groups import pack
from splatgain.v8_witness import evidence
from splatgain.v8_sparse import attach


class SelectedSupport(unittest.TestCase):
    def test_subset_matches_full(self):
        gen = torch.Generator().manual_seed(38)
        k = (100., 100., 63.5, 63.5)
        T = torch.eye(4).repeat(8, 1, 1)
        T[:, 0, 3] = torch.linspace(-.02, .02, len(T))
        z = torch.full((len(T), 128, 128), 2000, dtype=torch.int32)
        rgb = torch.randint(0, 256, (*z.shape, 3), dtype=torch.uint8, generator=gen)
        labels = (torch.arange(len(T)) >= 4).long()
        a = torch.zeros(5200, 14)
        a[:, :2] = 2.*torch.rand(len(a), 2, generator=gen)-1.
        a[:, 2] = 2.
        a[:, 3] = 1.
        a[:, 7:10] = .01
        a[:, 10] = .65
        b = a.roll(3,0)
        b[:, 2] = 2.02
        stream = (T, k, z, rgb, labels)
        ea, eb = (evidence(p,*stream,count=4)for p in (a,b))
        full = pack(a,b,ea,eb,*stream[:4],cap=1)
        sparse = pack(a,b,None,None,*stream[:4],cap=1)
        attach((a,b),sparse,*stream)
        for key in full:
            torch.testing.assert_close(full[key],sparse[key],rtol=1.e-5,atol=1.e-6)
        self.assertLess(full["ids"][..., 0].unique().numel(), len(a))
        self.assertRaises(ValueError, attach, (a,b),sparse,*stream)
