from itertools import product
import unittest
import torch
from splatgain.v8_alternatives import paired,possible


class Alternatives(unittest.TestCase):
    def test_visibility(self):
        q=torch.tensor([0.,0.,3.,3.,1.04])
        v=torch.tensor([0.,4.,0.,2.,1.])
        a=torch.tensor([0.,0.,.8,.9,.6])
        b=torch.tensor([0.,.7,0.,.5,.9])
        rows=dict(paired(q,v,a,b))
        for y in rows.values():
            self.assertEqual(y[:3].tolist(),[0.,4.,3.])
        self.assertAlmostEqual(float(rows["blend"][-1]),1.02,places=5)
        self.assertEqual(float(rows["near"][3]),2.)
        self.assertEqual(float(rows["opacity"][3]),3.)

    def test_relaxation_matches_exhaustive_enumeration(self):
        gen=torch.Generator().manual_seed(99)
        x=torch.rand(2,400,3,generator=gen,dtype=torch.double)*.5+.75
        x[1,:100,1]=0.
        truth=torch.tensor([1.12,.98,1.12],dtype=torch.double).expand(400,-1)
        idx=torch.arange(1200).view(-1,3)
        inv=torch.arange(400)//2
        sol=possible(*x,(idx,inv,200,truth))
        flags=[]
        for i,j,k in product(range(2),repeat=3):
            y=torch.stack((x[i,:,0],x[j,:,1],x[k,:,2]),-1)
            ok=((y>=.30)&(y<=8.)&((y-truth).abs()<=.10)).all(-1)
            flags.append((ok&((y[:,[0,2]]-y[:,1,None])>.1000001).all(-1)).reshape(200,2).any(1))
        self.assertEqual(int(sol["possible"]),int(torch.stack(flags).any(0).sum()))
        self.assertEqual(int(sol["either"]),int((flags[0]|flags[-1]).sum()))

    def test_empty_and_infeasible(self):
        m=torch.empty((0,3),dtype=torch.long)
        a=torch.zeros(3)
        self.assertEqual(int(possible(a,a,(m,m.flatten(),0,m.double()))["possible"]),0)
        z=torch.tensor([1.10,1.,1.10],dtype=torch.double)
        lines=(torch.arange(3)[None],torch.zeros(1,dtype=torch.long),1,z[None])
        q=possible(z,z,lines)
        self.assertEqual(int(q["all3"]),1)
        self.assertEqual(int(q["possible"]),0)
