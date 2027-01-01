import unittest
import numpy as np
import torch

from splatgain.v5_wire import encode,decode
from splatgain.v10_veto import remove,roll_active,collisions


class Veto(unittest.TestCase):
    def test_collision_categories(self):
        before=torch.tensor([.9,1.,.5,1.,.5,0.,1.])
        after=torch.tensor([1.,.5,.4,1.5,1.,.5,.2])
        measured=torch.tensor([1.,1.,1.,1.,1.,1.,0.])
        self.assertEqual(collisions(before,after,measured).tolist(),
                         [False,True,False,True,False,True,False])

    def test_silent_sites_and_equal_counts(self):
        g=np.tile(np.array([0.,0.,1.,1.,0.,0.,0.,.01,.01,.01,.9,.3,.2,.6],dtype="f"),(9,1))
        g[:,0]=np.arange(len(g))*.003
        g[-2:,10]=0.
        a=encode(g)
        active=decode(a)[:,10]>0
        reject=np.arange(len(g))<3
        shifted=roll_active(active,reject)
        self.assertFalse(np.array_equal(reject,shifted))
        for q in (reject,shifted):
            b=remove(a,q)
            self.assertEqual(len(a),len(b))
            self.assertEqual(int(np.sum(decode(b)[:,10]>0)),4)
            self.assertTrue(np.array_equal(decode(a)[:,:10],decode(b)[:,:10]))
        with self.assertRaises(ValueError):
            remove(a,~active)
