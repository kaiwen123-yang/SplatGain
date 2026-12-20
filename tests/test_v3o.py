"""Physical membership, budget isolation, replay integrity and held-region guards."""
import itertools
import unittest
import numpy as np
import torch
from splatgain.v3o_groups import partition,select,prepare,decide,materialize,signals
from splatgain.v3o_learn import Policy,objective,ARMS
from splatgain.v3o_pose import step,capped
from experiments.v3o_stream import propose,assess,settle,SeedMap,Ledger,Origins,record,ingest
from experiments.v3o_labels import context,apply_plan
from splatgain.real.sequence import Frame
from splatgain.v3_learn_data import packed


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(6)
        cls.rng=np.random.default_rng(22)

    def test_knapsack_exact(self):
        w=np.array([1,4,2,3,4,1,1,2,0])
        for _ in range(12):
            y=self.rng.normal(size=len(w))
            best=max(np.dot(y,m) for m in itertools.product([0,1],repeat=len(w)) if np.dot(w,m)==8 and not m[-1])
            picked=select(y,w,8)
            self.assertEqual(int(w[picked.numpy()].sum()),8)
            self.assertFalse(picked[-1])
            self.assertAlmostEqual(y[picked.numpy()].sum(),best,places=8)
        with self.assertRaises(ValueError):select(np.ones(4),[4,4,4,4],3)

    def test_no_chained_crossing_or_fake_members(self):
        p=torch.zeros(204,19)
        p[:,3:12]=torch.eye(3).flatten()
        p[:,0]=torch.arange(204)*.023
        p[1::4,2]=.001
        signals=np.tile([10,12],(102,1))
        signals[-4:]=-1
        table,owner=partition(p,signals)
        self.assertTrue((owner[-8:]==-1).all())
        self.assertTrue((owner[::2]==owner[1::2]).all())
        self.assertEqual(len(set(table[table>=0].tolist())),196)
        self.assertGreater(int((table>=0).sum(1).max()),2)
        for row in table:
            m=row[row>=0]
            if len(m):self.assertLessEqual(float(torch.cdist(p[m,:3],p[m,:3]).max()),.261)

    def test_camera_support_and_cap(self):
        A=self.rng.normal(size=(320,6))
        offsets=self.rng.normal(0,.001,size=320)
        px=np.array([[i%40,i//40] for i in range(320)])
        zero,report=step(A,offsets,px,.1,2.)
        self.assertEqual(report['admitted'],0)
        self.assertEqual(np.linalg.norm(zero),0)
        px=np.array([[i%20*8,i//20*7] for i in range(320)])
        zero,info=step(np.zeros_like(A),offsets,px,.1,2.)
        self.assertEqual(info['reason'],'weak_geometry')
        delta,info=step(A,A@np.array([.007,.004,.002,0.,0.,0.]),px,.03,2.)
        self.assertEqual(info['admitted'],1)
        self.assertLessEqual(np.linalg.norm(delta[:3]),.00500001)
        low,_=step(A,offsets,px,0.,2.)
        self.assertLess(np.linalg.norm(low[:3]),1.e-9)
        self.assertLessEqual(np.linalg.norm(capped(np.ones(6),1)[:3]),.00100001)

    def case(self):
        def view(i):
            z=np.full((120,160),1.95+i*.002,'f')
            if i>=3:z[2:13]=1.
            return Frame(str(i),float(i),np.array([[131.,0.,79.],[0.,131.,59.],[0.,0.,1.]]),
                      np.eye(4),np.full((120,160,3),.12*i,'f'),z)
        history=Origins()
        ledger=Ledger()
        state=SeedMap(max_additions=3072)
        for i in [1,2]:
            prev=state
            state=ingest(state,view(i))
            record(ledger,prev,state)
            history.record(prev,state,i)
        return state,history,ledger,context(ledger,history,prev,state,view(2),view(1)),view

    def test_whole_group_and_defer(self):
        state,history,ledger,block,view=self.case()
        x,src,f,q,k,prior=block
        for mode in ('direct','directwait'):
            plan=propose(f,None,mode)
            kept,stats=assess(f,plan,torch.rand(102,2),None,mode)
            assert ((kept<0)|(kept==plan)).all()
            _,actual=materialize(f,q,k,kept)
            self.assertEqual(int((actual>=0).sum()),48)
            for g in f['groups']:
                row=g[g>=0]
                if len(row):self.assertIn(int((actual[row]>=0).sum()),[0,len(row)])

    def test_bounded_attention_and_member_symmetry(self):
        _,_,_,block,_=self.case()
        _,_,f,_,_,_=block
        param=[]
        for arm in ARMS:
            m=Policy(arm,48,4,1)
            param.append(sum(x.numel() for x in m.parameters()))
            with torch.no_grad():
                x=m(f)[0]
                y=m(dict(f,groups=f['groups'].flip(1)))[0]
            torch.testing.assert_close(x,y,rtol=1.e-5,atol=1.e-6)
            self.assertTrue(torch.isfinite(x).all())
        self.assertEqual(len(set(param)),1)

    def test_actual_middle_frame_replayed_after_retention(self):
        from unittest.mock import patch
        state,history,ledger,block,frame=self.case()
        x,src,f,q,k,prior=block
        plan=propose(f,None,'direct')
        evidence=torch.rand(102,2)
        keep,stats=assess(f,plan,evidence,None,'direct')
        expected=ingest(apply_plan(state,x,f,q,k,keep,prior),frame(3))
        live=apply_plan(state,x,f,q,k,plan,prior)
        note=dict(writes=64)
        with patch('experiments.v3o_stream.evidence',return_value=evidence):
            actual,used=settle(state,(*block[:5],plan,prior,live,note,frame(2)),frame(4),ledger,history,
                                (3,frame(3)),'direct',None)
        self.assertEqual(expected.fingerprint,actual.fingerprint)
        self.assertEqual(note['retained'],48)
        self.assertEqual(note['rolled'],16)
        self.assertEqual(len(actual.counts),len(history.born))
        self.assertEqual(actual.last_time,3.)

    def test_frame_with_no_visible_members_is_masked(self):
        state,_,_,item,_=self.case()
        x,_,f,table,_,_=item
        v=dict(x['cur'])
        v['T']=torch.eye(4)
        v['T'][2,3]=50.
        data=signals(v,packed(state.field),x,f['groups'],f['owner'],table)
        self.assertEqual(float(data.abs().sum()),0.)
