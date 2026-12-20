import csv
from pathlib import Path
import unittest
import torch
import numpy as np
from splatgain.v3l_learn import Policy,relations,objective
from splatgain.v3k_learn import combine
from experiments.v3l_exchange import EXCHANGES,exchange
from experiments.v3l_trace import birth_uid
from experiments.v3l_influence import divergence

ROOT=Path(__file__).resolve().parents[1]/'results/v3l'


def rows(name):
    with (ROOT/(name+'.csv')).open() as f:return list(csv.DictReader(f))


class Protocol(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)

    def test_uid_is_identity_not_magnitude(self):
        def obs():
            return dict(T=torch.eye(4),inside=torch.ones(8,4,dtype=torch.bool),
                        pre=torch.rand(8,4,5),obs=torch.rand(8,4,4),uv=torch.rand(8,4,2)*3)
        p=torch.rand(8,19)
        x=dict(p=p,old=obs(),cur=obs(),ids=torch.arange(8))
        rev=torch.rand(8,12)
        G=relations(x,rev)
        self.assertTrue(torch.isfinite(G).all() and (G>=0).all() and (G.sum(2)<=1.00001).all())
        self.assertTrue((G.diagonal(dim1=1,dim2=2)==0).all())
        self.assertTrue(torch.equal(G,relations(dict(x,ids=8000-3*x['ids']),rev)))
        order=torch.randperm(8)
        y=dict(p=p[order],ids=order)
        for key in ('old','cur'):
            y[key]={k:v if k=='T' else v[order] for k,v in x[key].items()}
        self.assertTrue(torch.allclose(relations(y,rev[order]),G[:,order][:,:,order],atol=1.e-6))
        with self.assertRaises(ValueError):relations(dict(x,ids=torch.zeros(8)),rev)
        a=birth_uid(4,[5,8,0,1])
        self.assertTrue((a<0).all())
        self.assertEqual(len(np.unique(np.r_[a,birth_uid(5,[5,8,0,1])])),8)

    def test_guard_preserves_budget_and_mask(self):
        for _ in range(10):
            f=dict(valid=torch.rand(204,4)>.48,direct=torch.randn(204,4))
            # Narrowing and broadening are always nonidentity physical actions.
            f['valid'][:,1:3]=True
            props=torch.rand(204,4,19)
            output=(torch.randn(204),torch.randn(204,4))
            empty=f['valid'].clone()
            empty[0]=False
            with self.assertRaises(ValueError):combine(dict(f,valid=empty),props,None,'direct')
            base=combine(f,props,None,'direct')['act']
            for name in EXCHANGES:
                a=exchange(name,f,props,output)['act']
                self.assertEqual(int((a>0).sum()),64)
                self.assertTrue(f['valid'][a>0,a[a>0]-1].all())
                swaps=int(((a>0)&(base>0)&(a!=base)).sum())
                enters=int(((a>0)&(base==0)).sum())
                if name.endswith('act'):self.assertEqual(enters,0)
                if name.endswith('site'):self.assertEqual(swaps,0)
                if name.endswith('guard'):self.assertLessEqual(max(enters,swaps),8)

    def test_capacity_and_paired_action_sign(self):
        class Fixed:
            cfg={'arm':'trace'}
            def __init__(self,sign):self.sign=sign
            def __call__(self,f):return torch.zeros(4),self.sign*torch.eye(4)
        y=torch.zeros(4,4)
        mask=y.bool()
        pair=torch.zeros(4,4,4)
        pair[1,0,1]=1.
        loss=lambda sign:objective(Fixed(sign),{},y,mask,pair,pair)[0]
        self.assertTrue(loss(1)<loss(-1))
        params=[sum(t.numel() for t in Policy(a,48,4,1).parameters()) for a in ('trace','pool','noedge')]
        self.assertEqual(len(set(params)),1)

    def test_missing_pixels_and_opposing_changes(self):
        z=np.array([[1.,1.,1.,0.]])
        rgb=np.zeros((1,4,3),'u1')
        d=divergence(z,(rgb,np.array([[0.,1.,1.,1.]])),(rgb,np.array([[1.,0.,1.05,1.]])))
        self.assertEqual([d[x] for x in ['valid','both','hit_flips','improved','regressed']],[3,1,2,1,1])

    def test_paired_reports(self):
        t=rows('tum')
        self.assertEqual(len(t),287)
        self.assertEqual(sum(int(v['edits']) for v in t),3883520)
        for name in {v['scene'] for v in t}:
            q=[v for v in t if v['scene']==name]
            self.assertEqual(len(q),41)
            self.assertEqual(len({r['queries'] for r in q}),1)
            self.assertEqual(len({int(r['edits']) for r in q if r['arm']!='go'}),1)
        for row in rows('admission'):
            self.assertLessEqual(int(row['points'])+int(row['extra_points']),1250000)
        c=rows('corridor')
        self.assertEqual(len(c),44)
        for row in c:
            if row['arm'].endswith('_colour'):
                original,=[v for v in c if v['arm']==row['arm'][:-7] and v['fold']==row['fold']]
                self.assertTrue(all(row[k]==original[k] for k in row if k not in ('arm','psnr','ssim','lpips')))
        for row in rows('models'):
            self.assertEqual(int(row['params']),43217669)
            self.assertEqual(row['changes_zero_edges']=='0',row['arm']=='noedge')
