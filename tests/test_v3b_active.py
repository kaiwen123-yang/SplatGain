import unittest
import numpy as np
import torch
from splatgain.real.sequence import Frame
from splatgain.v3_learn_data import packet,packed
from splatgain.v3b_active import recent_packet
from splatgain.v3b_atlas import Atlas


def sample(i,z):
    return Frame(str(i),float(i),np.array([[30.,0.,5.],[0.,30.,5.],[0.,0.,1.]]),np.eye(4),
                 np.zeros((12,12,3),dtype='f'),np.full((12,12),z,dtype='f'))


class ActiveSubset(unittest.TestCase):
    def test_full_history_packet_equivalence(self):
        a=Atlas.empty()
        a,_=a.integrate(0,sample(0,1.))
        b,_=a.integrate(8,sample(8,2.))
        x,n=recent_packet(a,b,sample(8,2.),24,2)
        standard=packet(a.model,b.model,sample(8,2.),sample(0,1.),sites=24)
        self.assertEqual(n,len(b.uid))
        for k in ('p','ids','meta'):
            self.assertTrue(torch.equal(standard[k],x[k]))
        for side in ('cur','old'):
            for name in x[side]:
                self.assertTrue(torch.equal(standard[side][name],x[side][name]))

    def test_gather_keeps_global_indices(self):
        m=Atlas.empty()
        for i,z in [(0,1.),(8,2.),(16,3.)]:
            m,_=m.integrate(i,sample(i,z))
        current=sample(24,4.)
        n,_=m.integrate(24,current)
        x,count=recent_packet(m,n,current,24,2)
        self.assertLess(count,len(n.uid))
        self.assertTrue((n.seen[x['ids'].numpy()]>=16).all())
        self.assertTrue(torch.equal(x['p'],packed(n.model.field)[x['ids']]))
        self.assertEqual(x['meta'][:,0].sum(),12)
        with self.assertRaises(ValueError):
            recent_packet(m,n,current,24,0)
