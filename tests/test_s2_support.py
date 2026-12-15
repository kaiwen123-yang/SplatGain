import json
from pathlib import Path
import unittest
import numpy as np

from splatgain.reliability import Measurement, support


class SupportTests(unittest.TestCase):
    def test_flat_missing_and_occluded(self):
        def frame(time,z):
            return Measurement(time,np.eye(3),np.eye(4),np.full((7,7),z,float))
        f = frame(2,1)
        np.testing.assert_array_equal(support(f,[frame(1,1)])[3,3],np.ones(6))
        self.assertFalse(support(frame(2,0),[frame(1,1)]).any())
        weights = support(f,[frame(1,.5)])[3,3]
        self.assertEqual(weights[-1],0.)
        self.assertEqual(weights[-2],.5)
        with self.assertRaises(ValueError):
            support(f,[f])
        with self.assertRaises(ValueError):
            support(f,[frame(1,1),frame(0,1)])

    def test_uniform_mass_and_old_record(self):
        root = Path(__file__).resolve().parents[1]/"results"
        old = json.loads((root/"s1/supervision.json").read_bytes())["clips"]
        for k,c in json.loads((root/"s2/support.json").read_bytes())["clips"].items():
            self.assertEqual(c["paired"],len(c["events"])-1)
            for arm,d in c["paired_scores"].items():
                a,b = [np.asarray(d[name]) for name in ("weighted","uniform")]
                np.testing.assert_allclose(a[:,0],b[:,0])
                self.assertTrue(np.all(a[:,0]<=a[0,0]))
                self.assertTrue(np.all(a[:,3] <= 2*a[:,4]+1e-5))
                ref = old[k]["matched"][arm]["query"]
                self.assertEqual((a[0,1],a[0,2]),(ref["raw_common"][3],ref["ref_common"][3]))
