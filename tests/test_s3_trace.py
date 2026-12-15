import json
from pathlib import Path
import unittest
import numpy as np

from experiments.s3_trace import audit,subsets,KEYS
from experiments.s3_isolate import compare


class Trace(unittest.TestCase):
    def test_sensor_and_scan_can_reverse(self):
        a = np.array([[1.,2.],[np.inf,2.]])
        b = np.array([[2.,1.],[1.,np.inf]])
        raw = np.array([[2.,1.],[0.,2.]])
        ref = np.array([[1.,2.],[1.,0.]])
        r = audit(a,b,raw,ref)
        self.assertEqual(r["scan_common"][3],-2)
        self.assertEqual(r["sensor_common"][3],2)
        self.assertEqual(r["closer"][2,0],1)
        self.assertEqual(r["farther"][2,0],1)
        self.assertEqual(r["scan_only"][10],1)
        self.assertEqual(r["sensor_only"][12],1)

    def test_subsets_do_not_alter_ids(self):
        x = np.array([0,3,6,1,6,0])
        d = subsets(x,3)
        np.testing.assert_array_equal(d["first"]+d["later"],x)
        np.testing.assert_array_equal(d["expand"]+d["others"],x)
        self.assertEqual(d["first"].tolist(),[0,3,6,0,0,0])

    def test_redistribution_distinct_from_interaction(self):
        x = np.zeros((1,2,6,8))
        x[0,0,0,0] = 1
        d = compare(x,x[:,::-1],np.zeros((1,2,6,2)))["raw"]
        self.assertEqual(d["l1"][0],2)
        self.assertEqual(d["interaction_l1"][0],0)

    def test_recorded_support_and_replay(self):
        root = Path(__file__).resolve().parents[1]/"results"
        def read(name):
            return json.loads((root/name).read_bytes())["clips"]
        orig = read("s2/factorial_scores.json")
        trace = read("s3/trace.json")
        iso = read("s3/isolated.json")
        self.assertEqual(set(iso),set(trace))
        self.assertEqual(sum(r["interventions"] for r in iso.values()),7215)
        for name,rows in trace.items():
            old = orig[name]["arrival"]
            self.assertEqual(len(rows),20)
            for k in KEYS:
                r = rows[k]
                self.assertEqual(r["scan"][3],old[k]["total"][1]-old["keep"]["total"][1])
                self.assertEqual(sum(r["per"]),r["scan"][3])
                for scope in ("sensor","scan"):
                    np.testing.assert_array_equal(r[scope],np.add(r[scope+"_common"],r[scope+"_only"]))
                    self.assertEqual(sum(r[scope][3:7]),0)
                signs = sum(np.asarray(r[s]) for s in ("closer","similar","farther"))
                for dim,s in enumerate(("scan","sensor")):
                    np.testing.assert_array_equal(signs.sum(dim)[[2,0]],r[s+"_common"][1:3])
