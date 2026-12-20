"""Check the coupled solver, source identity and indivisible write rule on D57."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from splatgain.v3n_profile import Profile,camera,translate
from splatgain.v3n_surface import match,Origins
from splatgain.v3n_joint import select,materialize,prepare
from splatgain.v3n_learn import Policy
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packed
from experiments.v3n_stream import Ledger,ingest,record,context,intervene,accept,settle


class Coupling(unittest.TestCase):
    def test_profile_equals_dense_joint_solution(self):
        rng=np.random.default_rng(19)
        n,k=7,8
        A=rng.standard_normal((n,k,6))
        b,r,u=rng.standard_normal((3,n,k))*.1
        w=rng.uniform(50,900,(n,k))
        gate=np.arange(n)%2==0
        fit=Profile(A,b,r,u,w,gate)
        for mask in [np.zeros(n,bool),np.ones(n,bool),np.arange(n)>2]:
            y=(r-mask[:,None]*b).ravel()
            U=np.zeros((n*k,n))
            for j in np.flatnonzero(gate&mask):U[j*k:(j+1)*k,j]=u[j]
            J=np.column_stack([A.reshape(-1,6),U])
            lam=np.diag([1/.012**2]*3+[1/.006**2]*3+[1/.008**2]*n)
            x=np.linalg.solve(J.T@(w.ravel()[:,None]*J)+lam,J.T@(w.ravel()*y))
            cost=.5*((w.ravel()*(y-J@x)**2).sum()+x@lam@x)
            value,dx,dp=fit.evaluate(mask)
            np.testing.assert_allclose(np.r_[dx[0],dp[0]],x,atol=1e-10)
            self.assertAlmostEqual(value[0],cost,places=9)

    def test_joint_head_is_member_swap_equivariant(self):
        torch.manual_seed(3)
        for method in ('joint','mlp'):
            m=Policy(method,width=48,heads=4,depth=1)
            f=dict(nodes=torch.randn(8,2,148),geometry=torch.randn(8,4),
                   evidence=torch.randn(8,17,10),score=torch.randn(8,17))
            change=dict(f,nodes=f['nodes'].flip(1),evidence=f['evidence'][:,m.swap],score=f['score'][:,m.swap])
            for left,right in zip(m(f),m(change),strict=True):
                torch.testing.assert_close(left,right[:,m.swap],atol=2.e-6,rtol=1.e-5)
            self.assertEqual(m.swap[-1],16)

    def test_mask_no_fake_sources(self):
        uv=np.c_[np.arange(240)%20,np.arange(240)//20]
        xyz=np.column_stack([uv*.01,np.ones(len(uv))])
        normals=np.tile([0.,0.,1.],(240,1))
        src=np.tile([2,-1],(240,1))
        src[:44,1]=5
        ids,d,g=match(xyz,normals,uv,src,np.ones(240))
        self.assertEqual(len(np.unique(ids)),204)
        active=d[:,1]!=d[:,0]
        self.assertLessEqual(active.sum(),44)
        self.assertLess(active.sum(),32)
        with self.assertRaises(ValueError):
            select(torch.rand(102,17),torch.tensor(np.tile(active[:,None],(1,17))))
        # The clustered 44 observations yield only 23 disjoint pairs with this matching.
        src[:90,1]=5
        ids,d,g=match(xyz,normals,uv,src,np.ones(240))
        active=d[:,1]!=d[:,0]
        self.assertGreaterEqual(active.sum(),32)
        self.assertLess(active.sum(),102)
        plan=select(torch.rand(102,17),torch.tensor(np.tile(active[:,None],(1,17))))
        self.assertFalse((plan[~active]>=0).any())
        _,codes=materialize(torch.rand(102,17,2,19),plan)
        self.assertEqual((codes>=0).sum(),64)

    def test_whole_pair_rollback_and_voluntary_branch(self):
        choice=torch.full((102,),-1)
        choice[:32]=torch.arange(32)%17
        evidence=torch.zeros(102,2)
        evidence[:3,1]=2.
        evidence[3:32,0]=.4
        for mode,count in [('joint',8),('free',3),('noroll',0)]:
            kept,info=accept(mode,choice,evidence)
            _,codes=materialize(torch.rand(102,17,2,19),kept)
            self.assertEqual(int((codes>=0).sum()),64-2*count)
            self.assertEqual(info['rollback'],2*count)
            self.assertTrue(torch.equal(codes[0::2]<0,codes[1::2]<0))

    def test_replay_recreates_unchanged_births_and_surviving_edits(self):
        torch.set_num_threads(1)
        def view(i):
            rgb=np.full((120,160,3),.01*i,'f')
            z=np.ones((120,160),'f')*2.
            if i>=3:z[:4]=1.
            return Frame(str(i),float(i),np.array([[131.,0.,79.],[0.,131.,59.],[0.,0.,1.]]),np.eye(4),rgb,z)
        book,ledger=Origins(),Ledger()
        empty=SeedMap(max_additions=3072)
        old=ingest(empty,view(1))
        book.record(empty,old,1)
        record(ledger,empty,old)
        plain=ingest(old,view(2))
        book.record(old,plain,2)
        record(ledger,old,plain)
        x,src,geo,f,p,prior=context(ledger,book,old,plain,view(2),view(1))
        choice=select(f['score'],f['valid'])
        proposal=intervene(plain,x,p,choice,prior)
        e=torch.tensor([[.1,0.]]*204)
        e[:16]=torch.tensor([0.,.5])
        expect,_=accept('joint',choice,2*e.view(102,2,2).sum(1))
        target=ingest(intervene(plain,x,p,expect,prior),view(3))
        event={}
        with patch('experiments.v3n_stream.review',return_value=e):
            actual=settle('joint',ledger,book,(plain,x,p,choice,prior,proposal,event),(3,view(3)),view(4))
        self.assertEqual(actual.fingerprint,target.fingerprint)
        self.assertEqual(event['retained'],48)
        self.assertEqual(len(book.born),len(target.counts))
        self.assertGreater(len(target.counts),len(plain.counts))
        self.assertEqual(actual.frames,3)
