import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from splatgain.real.mapping import Config, State, propose, action_digest
from splatgain.real.sequence import Frame
from splatgain.b2.reallocate import tiled_proposal, refill


def fixture(size=(24,32)):
    h,w = size
    return Frame("0",0.,np.array([[20.,0,w/2],[0,20.,h/2],[0,0,1.]]),
                 np.eye(4),np.zeros((h,w,3),np.float32),np.ones((h,w),np.float32))


class TileTest(unittest.TestCase):
    def test_matches_b1_ties_borders_empty_and_holes(self):
        rng = np.random.default_rng(77)
        for h,w in [(24,32), (19,31), (4,6)]:
            frame = fixture((h,w))
            for kind in ("empty", "tied", "random", "partial"):
                pred = rng.random((h,w,5),dtype=np.float32)
                if kind=="tied":
                    pred[:,:,:3] = np.round(pred[:,:,:3])
                if kind=="partial":
                    frame.depth[pred[:,:,0]<.2] = 0
                    pred[pred[:,:,1]<.4,4] = np.inf
                if kind=="empty":
                    pred[...,4] = np.inf
                def render(*args):
                    return pred, None
                args = (State.empty(),frame,Config(),render)
                a, b = propose(*args), tiled_proposal(*args)[0]
                self.assertEqual(action_digest(a),action_digest(b))

    def test_only_supported_positive_refills(self):
        frame = fixture()
        pred = np.ones((*frame.size,5))
        action = {"peak_pixels":np.array([100,200,400]),"extra":np.empty((1,8))}
        self.assertFalse(len(refill(frame,action,pred,2)))
        pred[:,:,4] = 2.
        self.assertEqual(refill(frame,action,pred,1).tolist(),[1])
        self.assertEqual(refill(frame,action,pred,5).tolist(),[1,2])
        pred[:,:,4] = .5
        self.assertFalse(len(refill(frame,action,pred,2)))
