from dataclasses import replace
import unittest

import numpy as np
import torch
from splatgain.v3b_atlas import Atlas, WindowReplay
from splatgain.v3_track_anchor import covariance
from splatgain.real.sequence import Frame
from splatgain.v3_learn_data import packed, write_ready


def frame(i):
    return Frame(str(i),float(i),np.array([[50.,0.,3.],[0.,50.,3.],[0.,0.,1.]]),
                 np.eye(4),np.zeros((7,7,3),np.float32),np.ones((7,7),np.float32))


class Ownership(unittest.TestCase):
    def test_mixed_support_and_repeat_revision(self):
        m=Atlas.empty(2)
        for k in [0,8,16]:
            m,_=m.integrate(k,frame(k))
        old=m.model.fingerprint
        T=np.eye(4)
        T[0,3]=.03
        new, report=m.revise({0:T,16:T},'fixed')
        self.assertEqual(report['outside'],1)
        d=new.model.field.center-m.model.field.center
        np.testing.assert_allclose(d[:,0],.01,atol=1e-7)
        self.assertEqual(old,m.model.fingerprint)
        restored,_=new.revise({16:np.eye(4)},'fixed')
        np.testing.assert_allclose(restored.model.field.center,m.model.field.center,atol=1e-7)
        restored.audit()

    def test_rigid_and_covariance(self):
        m,_=Atlas.empty().integrate(0,frame(0))
        T=np.eye(4)
        T[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]]
        n,_=m.revise({0:T},'rigid')
        np.testing.assert_allclose(covariance(n.model.field),T[:3,:3]@covariance(m.model.field)@T[:3,:3].T)
        with self.assertRaises(ValueError):
            m.revise({0:-T})

    def test_split_deletion_and_reanchor(self):
        m,_=Atlas.empty().integrate(0,frame(0))
        ids=torch.tensor([1,4])
        x=dict(ids=ids,p=packed(m.model.field)[ids],meta=torch.ones((2,3)))
        changed,g,_=write_ready(m.model,x,x['p'],torch.eye(4)[[3,2]],max_splits=1)
        n=m.apply(changed,g)
        self.assertEqual(n.parent[-1],1)
        self.assertEqual(n.uid[-1],49)
        self.assertNotIn(4,n.uid)
        self.assertIn(49,n.history[0].uid)
        self.assertEqual(n.audit()['retired'],1)
        T=np.eye(4)
        T[2,3]=.01
        u,_=n.revise({0:T})
        np.testing.assert_allclose((u.model.field.center-n.model.field.center)[:,2],.01,atol=1e-7)
        with self.assertRaises(ValueError):
            m.apply(changed,g.flip(0))

    def test_window_replay_exact_and_no_id_reuse(self):
        w=WindowReplay(Atlas.empty(2))
        truth=Atlas.empty(2)
        T=np.eye(4)
        T[0,3]=.055
        for i in range(0,56,8):
            f=replace(frame(i),pose=T) if i==16 else frame(i)
            updates={16:np.eye(4)} if i==24 else ({32:T} if i==40 else {})
            m,_=w.push(i,f,updates)
            truth,_=truth.integrate(i,replace(frame(i),pose=T) if i==32 else frame(i))
            m.audit()
        self.assertEqual(m.model.fingerprint,truth.model.fingerprint)
        self.assertEqual(len(w.frames),2)
        self.assertGreater(m.next_id,len(m.uid))
