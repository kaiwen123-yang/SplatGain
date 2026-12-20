"""Local properties of the transaction, gate, exposure and target accounting."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packet
from splatgain.v3m_learn import decide,Policy
from splatgain.v3m_gate import lock
from splatgain.v3l_learn import packet as prepare
from experiments.v3m_stream import record,ingest,settle,Ledger
from experiments.v3m_labels import effect,measure,apply
from experiments.v3m_surface import cell,pick,projected
from experiments.v3m_identify import auc


class Reversible(unittest.TestCase):
    def frame(self,i):
        rgb=np.full((24,32,3),.1*i,dtype='f')
        depth=np.full((24,32),2.,dtype='f')
        if i>=3:depth[:5,:]=1.4
        return Frame(str(i),float(i),np.array([[28.,0.,15.5],[0.,28.,11.5],[0.,0.,1.]]),
                     np.eye(4),rgb,depth)

    def transition(self,drop):
        history=self.frame(1)
        current=self.frame(2)
        before=ingest(SeedMap(max_additions=3072),history)
        plain=ingest(before,current)
        ledger=Ledger()
        record(ledger,before,plain)
        x=packet(before,plain,current,history,sites=204)
        rev=ledger.revisions(plain,np.arange(len(plain.counts)),x)
        f,props=prepare(x,rev)
        actions=torch.full((204,),-1,dtype=torch.long)
        slots=torch.where(f['valid'][:,0])[0][:3]
        self.assertEqual(len(slots),3)
        actions[slots]=torch.tensor([0,1,2])
        prior=ledger.store[x['ids'],:6]
        staged=apply(plain,x,props,actions,prior)
        keep=actions.clone()
        keep[slots[:drop]]=-1
        expected=ingest(apply(plain,x,props,keep,prior),self.frame(3))
        evidence=torch.zeros(204,2)
        evidence[slots[:drop],1]=.1
        note=dict(rolled=0)
        entry=(plain,x,props,actions,prior,staged,note,True)
        with patch('experiments.v3m_stream.review',return_value=evidence):
            observed=settle(ledger,entry,self.frame(3),self.frame(4))
        self.assertEqual(note['rolled'],drop)
        self.assertEqual(note['retained'],3-drop)
        self.assertGreater(len(observed.counts),len(plain.counts))
        self.assertEqual(observed.fingerprint,expected.fingerprint)
        self.assertEqual(observed.frames,3)
        if drop==3:self.assertEqual(ingest(plain,self.frame(3)).fingerprint,observed.fingerprint)

    def test_full_rollback_exact_replay(self):self.transition(3)
    def test_mixed_rollback_exact_replay(self):self.transition(1)
    def test_commit_exact_replay(self):self.transition(0)

    def test_no_replacement_after_refusal(self):
        f=dict(valid=torch.ones(204,4,dtype=torch.bool),direct=torch.ones(204,4),
               current=torch.ones(204,4,9),past=torch.ones(204,4,9))
        f['past'][:17]=-1
        act=lock(f)
        self.assertEqual(int((act>=0).sum()),47)
        self.assertTrue((act[64:]==-1).all())
        heads=torch.ones(204,4,2)
        self.assertTrue((lock(f,(torch.ones(204),f['direct'],heads))==-1).all())
        self.assertEqual(int((decide(f,forced=True)>=0).sum()),64)
        f['direct'].neg_()
        self.assertTrue((decide(f)==-1).all())

    def test_corrections_and_regressions_do_not_cancel(self):
        v=dict(inside=torch.tensor([[1.,1.,1.,0.]]),obs=torch.ones(1,4,4))
        a=torch.ones(1,4,5)
        b=a.clone()
        a[0,0,3]=2.
        b[0,1,3]=2.
        b[0,2,4]=.2
        a[0,3,4]=0.
        fx=effect(measure(a,v),measure(b,v))
        self.assertEqual(fx[[0,1,2,3,6]].tolist(),[1.,2.,1.,2.,3.])

    def test_unique_oriented_surface(self):
        a=np.zeros((480,15),'f')
        a[:,3]=1.
        a[:,0]=np.arange(480)//2*.10
        a[:,2]=2.
        keys=cell(a)
        selected=pick(keys,np.arange(len(a)),np.linspace(0.,1.,len(a)))
        self.assertEqual(len(set(keys[selected])),204)
        self.assertTrue((selected%2==1).all())

    def test_occlusion_is_not_front_violation(self):
        p=np.zeros((3,15),'f')
        p[:,2]=[2.,2.5,1.7]
        img=np.zeros((480,640,3),'u1')
        z=np.full((480,640),2.)
        _,conflict,_,visible=projected(p,np.eye(4),np.eye(3),(img,z))
        self.assertEqual(conflict.tolist(),[False,False,True])
        self.assertEqual(visible.tolist(),[False,False,True])

    def test_auc_and_capacity(self):
        check=np.array([False,True,True,False])
        self.assertEqual(auc(check,np.array([1.,2.,3.,0.])),1.)
        self.assertEqual(auc(check,np.ones(4)),.5)
        self.assertEqual(auc(check&False,np.ones(4)),'')
        sizes={sum(p.numel() for p in Policy(name,48,4,1).parameters()) for name in ('dual','mlp','signed')}
        self.assertEqual(len(sizes),1)
