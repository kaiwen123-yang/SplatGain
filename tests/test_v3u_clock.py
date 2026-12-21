"""Trace actual control flow with numbered sensor frames, including the review read-ahead."""
import os,unittest,torch
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
with patch.dict(os.environ,{k:os.getenv(k,'.') for k in ('DATA','COR','BASE','VR','VQ','VS','VT','VP','OLD','LAST','PREV','PRIOR','V3O')}):
    from experiments import v3u_forks as forks,v3u_follow as follow

class CausalClock(unittest.TestCase):
    def exercise(self,module):
        p=SimpleNamespace(x={'ids':torch.arange(4)})
        book=SimpleNamespace(last=np.arange(4))
        reads=[1,2]
        scored=[]
        def packet(*args):
            reads.append(args[-1])
            return p,None,None
        def ingest(state,l,b,i,frame):
            self.assertEqual(i,frame)
            reads.append(frame)
            return state
        def raster(state,frame):
            self.assertEqual(max(reads),frame-1)
            scored.append(frame)
            return frame
        def transact(*args):
            reads.extend(args[-3:-1])
            return None,dict(delta=None,use=torch.ones(4,dtype=torch.bool),audit={'changed_owner':0})
        mocks=dict(camera=lambda f,d:f,render_dense=raster,append=ingest,packet=packet,
            apply=lambda s,*v:s,fork_memory=lambda *v:(None,book),commit_sources=lambda *v:None,
            settle=transact,decide=lambda *v:(None,None,0,0,0,0,None,0))
        with patch.multiple(module,**mocks):
            stream=[(i,i) for i in range(1,16)]
            args=(object(),p,dict(delta=None),None,None,stream,None)
            if module is forks:
                forks.future(*args,'policy')
                self.assertEqual(scored,[5,7])
            else:
                x=follow.forward(*args)
                self.assertEqual(scored,[5,7,11,15])
                self.assertEqual([len(x[i][1]) for i in scored],[1,2,4,6])

    def test_training_follower(self):self.exercise(forks)
    def test_endogenous_follower(self):self.exercise(follow)
