import json
from hashlib import sha256
from pathlib import Path
import unittest

import numpy as np
from splatgain.tiled import project


OUT = Path(__file__).resolve().parents[1]/"results/s2"


class Alignment(unittest.TestCase):
    def test_covariance_and_pixel_centres(self):
        field = dict(ids=np.arange(2,dtype=np.int64),center=np.array([[0,.05,1],[.3,-.2,2.]]),
                     orientation=np.repeat(np.eye(3)[None],2,axis=0),
                     log_scale=np.log([[.002,.005,.003],[.01,.002,.01]]),
                     opacity_logit=np.ones(2),rgb=np.zeros((2,3)))
        K = np.array([[600.,0.,314.],[0.,612.,237.],[0.,0.,1.]])
        small = K.copy()
        small[:2,2] -= 1.
        small[:2] /= 4.
        full = project(field,K,np.eye(4))[0]
        aligned = project(field,small,np.eye(4),blur_var=.09/16)[0]
        np.testing.assert_allclose(aligned[:,:2],(full[:,:2]-1)/4.)
        np.testing.assert_allclose(aligned[:,3:6],full[:,3:6]/16.)
        uncorrected = project(field,small,np.eye(4))[0]
        np.testing.assert_allclose(uncorrected[:,3]-aligned[:,3],.09*15/16.)
        with self.assertRaises(ValueError):
            project(field,K,np.eye(4),blur_var=0.)

    def test_corrected_labels_and_readbacks(self):
        scores = json.loads((OUT/"replay.json").read_bytes())["clips"]
        check = json.loads((OUT/"alignment.json").read_bytes())["clips"]
        self.assertEqual(sum(c["paired"] for c in check.values()),28)
        for c in check.values():
            self.assertLess(c["max_abs_error"],1.e-8)
        def verify(inputs,result):
            raw = (OUT/inputs).read_bytes()
            jobs = json.loads(raw)
            data = json.loads((OUT/result).read_bytes())
            self.assertEqual(data["decisions"],sha256(raw).hexdigest())
            self.assertEqual(len(jobs["traces"]),48)
            self.assertEqual(set(jobs["clips"]),set(check))
            self.assertEqual(set(data["clips"]),set(check))
            for name,clip in data["clips"].items():
                for stage in ["arrival","final"]:
                    old = scores[name][stage]
                    for k,r in clip[stage].items():
                        if k in old:
                            self.assertEqual(r,old[k])
                        self.assertEqual(sum(r["total"][:4]),sum(old["keep"]["total"][:4]))
                        self.assertEqual(sum(r["correct10"]),r["total"][1])
                        self.assertEqual(r["total"][1]-old["keep"]["total"][1],
                                         r["total"][5]-r["total"][6])
            return data["clips"]
        a = verify("retarget.json","recheck.json")
        b = verify("factorial.json","factorial_scores.json")
        for name in a:
            for stage in ("arrival","final"):
                for k in a[name][stage].keys() & b[name][stage].keys():
                    self.assertEqual(a[name][stage][k],b[name][stage][k])
