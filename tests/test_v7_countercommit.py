"""Exercise the actual candidate writer on CPU with and without a birth."""
import unittest
import torch
import numpy as np
from splatgain.v7_countercommit import commit,audit,opacity
from splatgain.v5_wire import encode,decode


class WriterTest(unittest.TestCase):
    def test_amount_and_permutation(self):
        g=torch.zeros(17,14)
        g[:,2]=2.
        g[:,3]=1.
        g[:,7:10]=.02
        g[1:,10:]=.5
        raw=encode(g.numpy())
        g=torch.tensor(decode(raw))
        T=np.eye(4)[None].repeat(2,axis=0)
        K=(64.,64.,31.5,31.5)
        def zeros(*tail):
            return torch.zeros(2,1,64,*tail)
        b=dict(levels=zeros(16),views=zeros(8,59),render=zeros(5),px=torch.arange(128).view(2,1,64).int(),
               previous=zeros(2,8)+.1,addresses=torch.arange(1,9)[None,None].expand(2,1,8))
        b["levels"][...,2]=1.
        b["views"][...,1]=1.
        b["views"][...,9:12]=.4
        p=dict(layer=zeros(3),birth=zeros()+.085,cause=zeros(4),pose=torch.zeros(2,6),
               old=torch.linspace(-.4,.4,8)[None,None].expand(2,1,8))
        p["layer"][...,0]=5.
        for count in (True,False):
            if not count:
                p["birth"].zero_()
            outputs=commit(raw,g,b,p,K,T,64,64,controls=True)
            audit(outputs,len(g))
            flex=opacity(outputs["flex"])
            self.assertEqual(len(flex)>len(g),count)
            self.assertTrue((flex[len(g):]==22).all())
            self.assertTrue((opacity(outputs["direct"])[len(g):]==56).all())
            self.assertEqual(opacity(outputs["swapped"])[0],0)
            self.assertEqual(int((opacity(outputs["swapped"])[len(g):]>0).sum()),len(flex)-len(g))

    def test_without_active_address(self):
        x=np.zeros((10,14),dtype="f")
        x[:,3]=1.
        x[:,7:10]=.06
        blob=encode(x)
        audit({k:blob for k in ("direct","flex","empty","swapped")},10)


if __name__=="__main__":
    unittest.main()
