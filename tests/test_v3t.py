import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from splatgain.v3t_options import NAMES,G,charge,choose_sets
from splatgain.v3t_learn import C,Selective,select,convert,learn,benefits

class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)
    def test_direct_quota_even_and_disjoint(self):
        for n in (32,48,102):
            for wide in (0,1):
                q=torch.rand(G,6);q[:,4:]+=10*wide
                legal=torch.ones(G,6,dtype=torch.bool)
                legal[n:]=False
                legal[::3,3]=False
                p=SimpleNamespace(inputs={'legal':legal})
                cue=torch.rand(G,24)
                with patch('splatgain.v3t_options.compare',return_value=(q,torch.zeros(G,9))):
                    plans,pars,_,allowed=choose_sets(p,cue)
                d,l,a,both,birth=plans[:5]
                self.assertTrue((allowed[0]))
                self.assertFalse(((l!=d)&(a!=d)).any())
                self.assertTrue(torch.equal(both,torch.where(l!=d,l,a)))
                self.assertEqual([charge(x) for x in plans],[64]*C)
                self.assertEqual(abs(int((birth>=4).sum()-(d>=4).sum())),2)
                self.assertTrue((plans[:,n:]==-1).all())
                self.assertTrue(torch.equal(d>=4,a>=4))
                self.assertTrue(torch.equal(pars[0],torch.zeros(G,9)))
    def test_zero_support(self):
        p=SimpleNamespace(inputs={'legal':torch.ones(G,6,dtype=torch.bool)})
        with patch('splatgain.v3t_options.compare',return_value=(torch.rand(G,6),torch.zeros(G,9))):
            plans,_,_,ok=choose_sets(p,torch.zeros(G,24))
        self.assertEqual(int(ok.sum()),1)
        self.assertEqual(int(select(torch.rand(1,C,2,2,2),ok[None],force=True)[0]),0)
    def test_gate_sign_and_units(self):
        y=torch.zeros(2,C,2,2,5)
        y[...,0,3]=10
        y[...,1,3]=90
        y[:,1,:,0,0]=1.
        y[:,2,:,1,0]=1.
        y[:,3,:,1,1]=1.
        p=convert(y)
        x=benefits(p)
        self.assertAlmostEqual(float(x[0,1]),1.5)
        self.assertAlmostEqual(float(x[0,2]),1.)
        self.assertAlmostEqual(float(x[0,3]),-1.1,places=5)
        ok=torch.ones(2,C,dtype=torch.bool)
        self.assertEqual(select(p,ok)[0].tolist(),[1,1])
        self.assertEqual(select(p,ok,tau=1.5)[0].tolist(),[0,0])
        ok[:,1]=False
        self.assertEqual(select(p,ok)[0].tolist(),[2,2])
        self.assertLess(float(learn(p,y)),float(learn(p.flip(-1),y)))
    def test_horizon_mask(self):
        y=torch.rand(2,C,2,2,5)
        y[...,3]=100
        p=torch.rand(2,C,2,2,2)
        x=learn(p,y,True)
        y[:,:,1,:,0]*=15.
        torch.testing.assert_close(x,learn(p,y,True))
    def test_pool_and_attention(self):
        f=dict(x=torch.randn(1,G,344),valid=torch.ones(1,G,dtype=torch.bool),cam=torch.randn(1,13),
               edges=torch.rand(1,3,G,G)/G,action=torch.rand(1,C,G,24),cue=torch.rand(1,G,24))
        f['valid'][0,-2:]=False
        f['edges'][:,:,-2:]=0
        f['edges'][:,:,:,-2:]=0
        perm=torch.randperm(G);n=[]
        for kind in ('selective','pool','noedge','local','plain','short'):
            m=Selective(kind,36,3)
            n.append(sum(p.numel() for p in m.parameters()))
            a=m(f)
            b=m(dict(f,x=f['x'][:,perm],valid=f['valid'][:,perm],cue=f['cue'][:,perm],
                     action=f['action'][:,:,perm],edges=f['edges'][:,:,perm][:,:,:,perm]))
            torch.testing.assert_close(a,b,rtol=1.e-5,atol=1.e-5)
            a.sum().backward()
            self.assertTrue(m.output[1].weight.grad.isfinite().all())
        self.assertEqual(len(set(n)),1)

if __name__=='__main__':unittest.main()
