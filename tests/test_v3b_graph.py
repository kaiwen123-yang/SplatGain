import os
import unittest

import torch
from splatgain.v3b_graph import Captured, dummy, refresh
from splatgain.v3b_learn import DelayedOperator
from splatgain.v3_learn_data import move


class CaptureInputs(unittest.TestCase):
    def test_static_contract(self):
        x=dummy(17)
        y=dummy(17)
        y['old']['obs'].add_(.1)
        refresh(x,y)
        self.assertTrue(torch.equal(x['old']['obs'],y['old']['obs']))
        with self.assertRaises(ValueError):
            refresh(x,dict(y,future=y['cur']))
        with self.assertRaises(ValueError):
            refresh(x,dict(y,ids=y['ids'].float()))
        with self.assertRaises(ValueError):
            refresh(x,dummy(18))

    @unittest.skipUnless(os.environ.get('SPLATGAIN_CUDA_TEST')=='1' and torch.cuda.is_available(),
                         'requires opt-in CUDA tests')
    @torch.no_grad()
    def test_capture_refresh_and_isolation(self):
        m=DelayedOperator(dict(width=64,depth=1,heads=4)).cuda().eval()
        graph=Captured(m,'full',128)
        x=move(dummy(25),'cuda')
        prior=graph(x,128,'full')
        saved=prior.observed.clone()
        x['cur']['obs'][:,:,:3].add_(.5)
        y=graph(x,128,'full')
        reference=m(x,128,'full')
        torch.testing.assert_close(reference.delta,y.delta)
        torch.testing.assert_close(reference.observed,y.observed)
        self.assertTrue(torch.equal(saved,prior.observed))
        self.assertFalse(torch.equal(saved,y.observed))
        with self.assertRaises(ValueError):
            graph(x,128,'no_history')
