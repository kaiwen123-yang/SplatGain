import csv
import unittest
from pathlib import Path
import numpy as np
import torch
from experiments.v3k_attribution import allocation
from experiments.v3k_blocked import folds
from experiments.v3k_budget import admit
from experiments.v3k_single import swap
from experiments.v3k_neighbour import share
from experiments.v3k_register import refine,samples

BASE=Path(__file__).resolve().parents[1]/'results/v3k'


def table(name):
    with (BASE/f'{name}.csv').open() as f:return list(csv.DictReader(f))


class Reports(unittest.TestCase):
    def test_two_independent_towers_matched_history(self):
        models=table('learn/models')
        self.assertEqual(len(models),18)
        self.assertEqual({r['params'] for r in models},{'42763013'})
        self.assertEqual(sum(int(r['steps']) for r in models),15552)
        for r in table('learn/forks_split'):
            self.assertEqual(int(r['branches']),4*int(r['prefixes']))
            self.assertEqual(int(r['edits']),64*int(r['branches']))

    def test_terminal_cost_and_frozen_control(self):
        rows=table('learn/stream_detail')
        self.assertEqual((len(rows),sum(int(r['queries']) for r in rows)),(256,5184))
        original=table('learn/stream_macro')
        for r in original:
            same=[q for q in rows if q['readout']==r['readout'] and q['arm']==r['arm']]
            self.assertEqual(len(same),int(r['n']))
            self.assertAlmostEqual(float(r['mae_cm']),np.mean([float(q['mae_cm']) for q in same]))
        for r in rows:
            if r['arm']!='seed':
                self.assertEqual(int(r['edits']),64*(int(r['writes'])-1))
            if r['arm']=='act':self.assertEqual(int(r['site_changes']),0)
            if r['arm']=='site':self.assertEqual(int(r['shared_swaps']),0)
        for r in table('learn/factorial'):
            self.assertAlmostEqual(float(r['site_mm'])+float(r['action_mm']),float(r['total_mm']))
        s,a,z=allocation(dict(direct=10,site=12,act=8,split=8))
        self.assertAlmostEqual(s+a,2.)
        self.assertAlmostEqual(z,2.)

    def test_probes_and_optimizer_use_their_own_world(self):
        score=table('probes')
        self.assertEqual(len(score),15)
        for i in ('1','2','3'):
            common={r['common'] for r in score if r['fold']==i}
            self.assertEqual(len(common),1)
            self.assertGreater(int(next(iter(common))),0)
        records=table('pivot_graph')
        old=table('graph')
        self.assertEqual(len(records),12)
        for r,o in zip(records,old,strict=True):
            self.assertNotEqual(r['held'],r['source'])
            for key in ['held','source','used','links','accepted']:
                self.assertEqual(r[key],o[key])
        for d in table('pivot_review'):
            self.assertLessEqual(int(d['accepted']),int(d['localized']))

    def test_time_blocks_do_not_share_edges(self):
        edges=[(i,i+3300,None,0) for i in range(0,2500,32)]
        held=[]
        for _,train,test in folds(edges):
            self.assertTrue(all(abs(a-i)>24 and abs(b-j)>24 for a,b,_,_ in train for i,j,_,_ in test))
            held+=test
        self.assertEqual(sorted(held),edges)

    def test_preserve_all_candidates_even_in_sparse_block(self):
        grid=np.arange(1122)
        kept=admit(grid,grid[:204])
        self.assertEqual(len(kept),204)
        np.testing.assert_array_equal(kept,grid[:204])
        with self.assertRaises(ValueError):admit(grid,np.zeros(204,'i8'))

    def test_single_change_and_neighbour_support(self):
        x=torch.zeros(204,dtype=torch.long)
        x[:64]=2
        y=x.clone()
        y[4]=3
        y[12],y[130]=0,4
        for mode in ('location','action'):
            result,ids=swap(x,y,torch.ones_like(x)*2,mode,3)
            self.assertEqual(int((result>0).sum()),64)
            self.assertEqual(len(ids),2 if mode=='location' else 1)
        W=share(torch.ones((204,204)),torch.arange(64))
        self.assertEqual(W[:64].sum(),0.)
        self.assertEqual(W[:,64:].sum(),0.)
        torch.testing.assert_close(W[64:].sum(1),torch.ones(140))

    def test_missing_evidence_does_not_move_camera(self):
        origin=np.eye(4)
        K=np.array([[450.,0,320],[0,450.,240],[0.,0.,1.]])
        obs=samples(np.zeros((480,640),'f'),K)
        T,ok,d=refine(origin,obs,[],K)
        self.assertFalse(ok)
        self.assertEqual(d,0.)
        np.testing.assert_array_equal(T,origin)
