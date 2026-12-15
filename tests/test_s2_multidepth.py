import json
import os
from pathlib import Path
import sys
import unittest
import numpy as np

from splatgain.birth import apply,MENU
from splatgain.tiled import Tiled
from splatgain.multidepth import MultiDepth
from splatgain.real.sequence import Frame


@unittest.skipUnless(sys.platform=="linux","requires Linux")
class SharedRenderer(unittest.TestCase):
    def compare(self,device):
        gen = np.random.default_rng(179)
        n = 90
        field = dict(ids=gen.permutation(n).astype(np.int64),
                     center=gen.uniform(-1.,1.,(n,3))+[0,0,.9],
                     orientation=np.broadcast_to(np.eye(3),(n,3,3)).copy(),
                     log_scale=np.log(gen.uniform(.01,.25,(n,3))).astype(np.float32),
                     opacity_logit=gen.uniform(-2,3,n).astype(np.float32),
                     rgb=gen.uniform(size=(n,3)))
        field["center"][0:4] = [0.,0.,1.]
        f = Frame("test",1.,np.array([[22.,0,11],[0,24.,8],[0,0,1.]]),
                  np.eye(4),np.zeros((17,23,3)),np.ones((17,23)))
        axis = np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
        backend = Tiled(device,blur_var=.09/16.)
        shared = MultiDepth(backend)
        for reg in (np.full(n,-1),np.zeros(n),gen.integers(-1,2,n)):
            z = shared(field,reg,axis,f)
            for i,k in enumerate(MENU):
                v = apply(field,np.where(reg>=0,i,0),axis)
                expected = backend(v,f.K,f.pose,f.size)[0][...,5]
                np.testing.assert_array_equal(z[k],expected)
            prepared = shared.prepare(field,reg,axis,f)
            with self.assertRaises(ValueError):
                prepared(-1)
            for group in (0,1,4):
                isolated = prepared(group)
                for i,k in enumerate(MENU):
                    v = apply(field,np.where(reg==group,i,0),axis)
                    expected = backend(v,f.K,f.pose,f.size)[0][...,5]
                    np.testing.assert_array_equal(isolated[k],expected)

    def test_partial_tiles_empty_mixed_ties_cpu(self):
        self.compare("cpu")

    @unittest.skipUnless(os.getenv("SPLATGAIN_TILED_CUDA")=="1","requires CUDA opt-in")
    def test_partial_tiles_empty_mixed_ties_cuda(self):
        self.compare("cuda")


class OutputChecks(unittest.TestCase):
    def test_streams_and_depth_receipts(self):
        def read(name):
            return json.loads((Path(__file__).resolve().parents[1]/f"results/s2/{name}.json").read_bytes())
        rows = [r for seq in read("depth_bench")["clips"].values() for r in seq]
        self.assertEqual(len(rows),38)
        self.assertEqual(sum(r["differences"] for r in rows),0)
        self.assertEqual(sum(r["pixels"] for r in rows),38*21*160*120)
        a,b = read("live")["arms"],read("live_shared")["arms"]
        self.assertEqual(set(a),set(b))
        for key,arm in a.items():
            for stage in ("arrival","final"):
                for stat in ("counts","psnr_db","regions","per_view"):
                    self.assertEqual(arm[stage][stat],b[key][stage][stat])
            for x,y in zip(arm["events"],b[key]["events"],strict=True):
                self.assertEqual(x["frame_hash"],y["frame_hash"])
                if "edit" in x:
                    self.assertEqual(x["edit"]["actions"],y["edit"]["actions"])
                    self.assertEqual(x["state"],y["state"])
