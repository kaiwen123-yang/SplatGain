import unittest
from dataclasses import replace

import numpy as np
import torch

from splatgain.v3_learn_data import packed, write_ready
from splatgain.v3b_atlas import Atlas
from splatgain.real.sequence import Frame


def example(i):
    depth=np.ones((9,9),'f')
    depth[:,:(i%5)]=2.
    return Frame(str(i),float(i),np.array([[40.,0.,4.],[0.,40.,4.],[0.,0.,1.]]),
                 np.eye(4),np.zeros((9,9,3),'f'),depth)


class Compact(unittest.TestCase):
    def test_equivalent_mixed_history_and_sparse_ids(self):
        a=Atlas.empty(4)
        rng=np.random.default_rng(125)
        for i in range(12):
            a,_=a.integrate(i,example(i))
            if i==7:
                a=replace(a,next_id=a.next_id+100000)
            ids=torch.from_numpy(rng.choice(len(a.uid),40,replace=False))
            actions=np.full(40,i) if i<4 else rng.integers(4,size=40)
            x=dict(ids=ids,p=packed(a.model.field)[ids],meta=torch.ones(40,3))
            logits=torch.eye(4)[actions]
            diff=x['p'].clone()
            diff[:,2]+=.015
            before=a.model.fingerprint
            m,g,s=write_ready(a.model,x,diff,logits,max_splits=6)
            n,h,t=write_ready(a.model,x,diff,logits,max_splits=6,compact=True)
            self.assertEqual(s,t)
            self.assertTrue(torch.equal(g,h))
            self.assertEqual(m.fingerprint,n.fingerprint)
            left=a.apply(m,g)
            right=a.apply(n,h,compact=True)
            self.assertEqual(left.audit(),right.audit())
            for field in ['uid','seen','parent','owner']:
                np.testing.assert_array_equal(getattr(left,field),getattr(right,field))
            for l,r in zip(left.history,right.history,strict=True):
                np.testing.assert_array_equal(l.uid,r.uid)
                np.testing.assert_array_equal(l.pixels,r.pixels)
            self.assertEqual(a.model.fingerprint,before)
            a=right
