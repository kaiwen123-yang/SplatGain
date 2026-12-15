from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None


ROOT = Path(__file__).resolve().parents[1]/"results/s4"


class DirectTest(unittest.TestCase):
    @unittest.skipUnless(torch is not None,"requires PyTorch")
    def test_constant_plane_and_no_editable_points(self):
        from splatgain.direct import descriptor,Direct
        from splatgain.real.sequence import Frame
        torch.set_num_threads(1)
        f = [Frame(str(i),i,np.diag([100.,100.,1.]),np.eye(4),np.ones((120,160,3)),np.ones((120,160))) for i in range(3)]
        x = descriptor({"log_scale":np.zeros((1,3))},np.array([-1]),f)
        self.assertEqual(x.shape,(48,3,15))
        np.testing.assert_allclose(x[...,:3],400.)
        np.testing.assert_allclose(x[...,[3,4,6,7,8]],0.)
        # Neighbours outside the field of view are unavailable, even on a perfect plane.
        border = np.zeros((6,8,3))
        border[[0,-1],:,:] += 20
        border[:,[0,-1],:] += 20
        np.testing.assert_array_equal(x[...,5],border.reshape(48,3))
        np.testing.assert_array_equal(x[...,-3:],0.)
        with self.assertRaises(ValueError):
            descriptor({"log_scale":np.zeros((1,3))},np.array([-1]),f[::-1])
        for mode in ("time","local"):
            net = Direct(mode)
            self.assertEqual(sum(p.numel() for p in net.parameters()),90860)
            self.assertEqual(net(torch.tensor(x)[None],torch.zeros(1,48)).sum(),0)

    def test_live_inputs_and_expiry(self):
        for suite in ("direct","periodic","bounded"):
            docs = json.loads((ROOT/(suite+"_deadline.json")).read_bytes())["clips"]
            for n,result in docs.items():
                raw = (ROOT/suite/(n+".json")).read_bytes()
                self.assertEqual(sha256(raw).hexdigest(),result["source"])
                doc = json.loads(raw)
                self.assertNotIn(n,doc["train"])
                ctrl = doc["arms"]["keep"]
                self.assertEqual(doc["orders"][0],doc["orders"][1][::-1])
                for k,v in doc["arms"].items():
                    self.assertEqual(v["centres"],ctrl["centres"])
                    self.assertEqual(v["arrival"]["per_view"][-1],v["final"]["per_view"][-1])
                    if k.startswith("bounded_"):
                        for check,action in zip(v["checks"],v["actions"],strict=True):
                            expected = "".join(a if good=="1" else "0" for a,good in
                                               zip(check["proposed"],check["allowed"],strict=True))
                            self.assertEqual(action,expected)
                    if k.startswith("periodic_"):
                        permit = False
                        for j,(check,action) in enumerate(zip(v["checks"],v["actions"],strict=True)):
                            self.assertEqual("mass" in check,j%3==0)
                            if j%3==0:
                                permit = check["balance"]+.05*check["mass"]>0
                            self.assertEqual(check["allowed"],permit)
                            self.assertEqual(action,check["proposed"] if permit else "0"*48)
                for k,trials in result["arms"].items():
                    self.assertEqual(len(trials),2)
                    for trial in trials:
                        for p in ("100","150"):
                            for i,r in enumerate(trial[p]["latest"]):
                                self.assertTrue(-1<=r<=3*i+2)
                                if r==3*i+2:
                                    self.assertEqual(trial[p]["per_view"][i],doc["arms"][k]["arrival"]["per_view"][i][1:3])
