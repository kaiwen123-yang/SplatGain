import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from splatgain.v3s_options import choices,charge
from splatgain.v3s_learn import Conditional,relations,rank,loss

class ConditionalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        torch.set_num_threads(1)
    def test_options(self):
        for n in [32,85,102]:
            q=torch.randn(102,6)
            legal=torch.ones(102,6,dtype=torch.bool)
            legal[n:]=False
            legal[::2,3]=False
            p=SimpleNamespace(inputs=dict(legal=legal,metric=torch.rand(102,6,2)))
            with patch('splatgain.v3s_options.compare',return_value=(q,torch.zeros(102,9))):
                z,par,_=choices(p)
            self.assertEqual([charge(a) for a in z],[64]*6)
            self.assertTrue(torch.equal(z[0]>=4,z[2]>=4))
            self.assertTrue(torch.equal(z[0]>=0,z[2]>=0))
            self.assertTrue(torch.equal(z[3],torch.where(z[0]!=z[1],z[1],z[2])))
            self.assertTrue((z[:,n:]==-1).all())
            self.assertTrue(torch.equal(z[4],z[0]))
            self.assertTrue(torch.equal(z[5],z[3]))
    def test_sources(self):
        m=torch.randn(102,6,10,10)
        p=SimpleNamespace(inputs=dict(legal=torch.ones(102,6,dtype=torch.bool),moment=m.transpose(-1,-2)@m,allow=torch.tensor(1.)),
            src=torch.randint(0,12,(102,2)),x=dict(p=torch.randn(204,19),cur=dict(T=torch.eye(4),uv=torch.randn(204,4,2))))
        p.inputs['legal'][-1]=False
        a=relations(p)
        p.src=p.src*3+100
        self.assertTrue(torch.equal(a,relations(p)))
        self.assertFalse(a[:,-1].any() or a[:,:,-1].any())
    def test_units(self):
        pred=torch.zeros(1,6,2,2)
        pred[0,1,:,0]=torch.tensor([1.,2.])
        pred[0,2,:,1]=1
        self.assertEqual(rank(pred)[0,1],1.5)
        self.assertEqual(rank(pred,True)[0,1],1)
        self.assertEqual(rank(pred)[0,2],-1)
        y=torch.zeros(1,6,2,7)
        self.assertEqual(float(loss(pred,y)),0.)
        y[...,6]=100
        y[...,:2]=pred
        self.assertLess(loss(pred,y),loss(pred.flip(-1),y))
    def test_padding_and_order(self):
        f=dict(x=torch.randn(1,102,344),cam=torch.randn(1,13),edges=torch.rand(1,3,102,102)/102,
               action=torch.randn(1,6,102,24),valid=torch.ones(1,102,dtype=torch.bool))
        f['valid'][0,-1]=False
        f['edges'][:,:,-1]=0;f['edges'][:,:,:,-1]=0
        perm=torch.randperm(102)
        for arm in ('relation','pool','local'):
            m=Conditional(arm,36,3)
            a=m(f)
            b=m(dict(f,x=f['x'][:,perm],action=f['action'][:,:,perm],valid=f['valid'][:,perm],edges=f['edges'][:,:,perm][:,:,:,perm]))
            torch.testing.assert_close(a,b,atol=1.e-5,rtol=1.e-5)
            f['x']=f['x'].clone(); f['x'][0,-1]+=90.
            torch.testing.assert_close(a,m(f),atol=1.e-5,rtol=1.e-5)
            a.sum().backward()
            self.assertTrue(m.control.weight.grad.isfinite().all())
if __name__=='__main__':unittest.main()
