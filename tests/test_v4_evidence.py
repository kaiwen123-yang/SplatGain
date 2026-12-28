"""Numerical and boundary checks. Do not require the research datasets."""
import os
import unittest
from unittest.mock import patch
import numpy as np


class DetailEvidence(unittest.TestCase):
    def test_protected_bytes(self):
        from splatgain.v3x_compact import pack, unpack
        from splatgain.v4_evidence import encode
        g=np.zeros((3,14),dtype="f")
        g[:,3]=1.
        g[:,7:10]=.01
        g[:,10]=.8
        g[:,0]=[-1,0,1]
        raw=pack(g)
        moved=unpack(raw)
        moved[1,0]=.5
        moved[0,11]=.9
        a=unpack(encode(raw,moved,["rgb"]))
        b=unpack(encode(raw,moved,["position"]))
        self.assertTrue(np.array_equal(a[:,:11],unpack(raw)[:,:11]))
        self.assertTrue(np.array_equal(b[:,3:],unpack(raw)[:,3:]))
        self.assertGreater(a[0,11],.8)
        self.assertAlmostEqual(b[1,0],.5,places=4)
        moved[1,3]=np.nan
        with self.assertRaises(ValueError):
            encode(raw,moved,["rgb"])

    def test_equal_sample_counts(self):
        import torch
        from splatgain.v4_evidence import masks
        c=torch.zeros(4,48,64,3)
        d=torch.ones(4,48,64)
        d[:,12:18,30:35]=2
        full,edge,even=masks(c,d)
        self.assertEqual(float(full.sum()),d.numel())
        self.assertEqual(float(edge.sum()),float(even.sum()))
        self.assertEqual(float(edge.sum()),d.numel()/8)

    @unittest.skipUnless(os.name=="posix","D57 queue uses flock")
    def test_projection(self):
        with patch.dict(os.environ,SG_RUN=os.environ.get("SG_RUN",".")):
            from experiments.v4_controls import distance
        A=np.ones((2,1))
        self.assertLess(distance(np.ones(2),A),1e-12)
        self.assertAlmostEqual(distance(np.array([1.,-1.]),A),2**.5)
        self.assertAlmostEqual(distance(np.array([1.,-1.]),np.zeros((2,4))),2**.5)

    def test_bounded_raw_depth(self):
        # The registered code is compared against the actual CUDA input cutoff.
        import tempfile
        import hashlib
        import json
        from pathlib import Path
        if os.name!="posix":
            self.skipTest("D57 clock only")
        with patch.dict(os.environ,SG_RUN=os.environ.get("SG_RUN","."),SG_V3=".",BASE="."):
            from experiments import v4_clock
        with tempfile.TemporaryDirectory() as d,patch.object(v4_clock,"ROOT",Path(d)):
            folder=Path(d)/"run/native1/test"
            folder.mkdir(parents=True)
            z=np.zeros(307200,dtype="<u2")
            z[:4]=[1499,1500,40000,40001]
            c=bytes(921600)
            raw=c+z.tobytes()
            z[[0,3]]=0
            clean=c+z.tobytes()
            (folder/"fine.bin").write_bytes(bytes(24)+clean)
            (folder/"joint.json").write_text(json.dumps({"fine_data":hashlib.sha256(clean).hexdigest()}))
            p=folder/"input"
            p.write_bytes(bytes(24)+raw)
            q=dict(writes=1,detail=3,fine_data=hashlib.sha256(raw).hexdigest())
            v4_clock.verify_fine("test",p,q)
            z[1]=1501
            p.write_bytes(bytes(24)+c+z.tobytes())
            q["fine_data"]=hashlib.sha256(c+z.tobytes()).hexdigest()
            with self.assertRaises(AssertionError):
                v4_clock.verify_fine("test",p,q)
