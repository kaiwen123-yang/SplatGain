from threading import Event
from dataclasses import replace
import unittest
import numpy as np
import torch
from splatgain.real.sequence import Frame
from splatgain.v3b_atlas import Atlas
from splatgain.v3b_publish import Hub, last_ready
from splatgain.v3b_patch import Patch
from splatgain.v3_learn_data import packed, write_ready


def advance(hub,i):
    _,old=hub.snapshot(True)
    f=Frame(str(i),float(i),np.eye(3),np.eye(4),np.zeros((6,6,3)),np.ones((6,6)))
    new,_=old.integrate(i,f)
    return hub.publish(new),new


class Delivery(unittest.TestCase):
    def test_deferred_version_is_not_visible_before_host_completion(self):
        hub=Hub(Atlas.empty())
        tag,base=advance(hub,0)
        gate=Event()
        start=Event()
        def wait(m):
            start.set()
            gate.wait()
            return 1,{}
        try:
            hub.request(0,wait,tag)
            self.assertTrue(start.wait(5))
            self.assertIsNone(hub.latest)
            hub.snapshot(True)
            hub.publish(replace(base,epoch=1,key=8))
        finally:
            gate.set()
            hub.finish()
        self.assertIsNone(hub.latest)
        self.assertEqual(hub.events[0]['status'],'wrong_anchor')
        self.assertEqual(hub._commit(tag,base,float('inf')),'wrong_anchor')

    def test_expiry_busy_coalescing_and_ready(self):
        hub=Hub(Atlas.empty())
        tag,m=advance(hub,0)
        waiter,started=Event(),Event()
        def delay(old):
            started.set()
            waiter.wait()
            return 0,{}
        try:
            hub.request(0,delay,tag)
            self.assertTrue(started.wait(5))
            hub.propose(tag,0,-1,lambda:(m,{}),sync=True)
            self.assertEqual(hub.events[-1]['status'],'expired')
            b,new=advance(hub,8)
            hub.request(1,lambda m:(1,{}),b)
            self.assertEqual(hub._commit(tag,m,float('inf')),'obsolete')
            hub.propose(b,1,float('inf'),lambda:(new,{}),lambda m:(2,{}),sync=True)
        finally:
            waiter.set()
            hub.finish()
        self.assertEqual(hub.latest,(8,0,1,2))
        self.assertIn('superseded',[e['status'] for e in hub.events])
        r=last_ready(hub.events,hub.epochs,hub.now())
        self.assertEqual((r['index'],r['edit']),(8,1))
        self.assertIsNone(last_ready(hub.events,[(hub.now(),1)],hub.now()))

    def test_sparse_journal_exact_reproduction(self):
        hub=Hub(Atlas.empty())
        _,m=advance(hub,0)
        ids=torch.tensor([5,1,3,16,9])
        x=dict(ids=ids,p=packed(m.model.field)[ids],meta=torch.ones((5,3)))
        proposal=x['p'].clone()
        proposal[:,0]+=.01
        out,g,_=write_ready(m.model,x,proposal,torch.eye(4)[[3,2,3,1,0]],max_splits=2)
        p=Patch.capture(m,out,g,ids.numpy())
        actual=m.apply(out,g)
        replay=p.apply(m)
        self.assertEqual(replay.model.fingerprint,actual.model.fingerprint)
        for k in ('uid','owner','parent','seen'):
            np.testing.assert_array_equal(getattr(actual,k),getattr(replay,k))
        with self.assertRaises(ValueError):
            p.apply(replace(m,uid=m.uid+1))
        hub.finish()
