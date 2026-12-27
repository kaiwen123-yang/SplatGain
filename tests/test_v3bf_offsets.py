import unittest
import numpy as np
try:
    from splatgain.v3bf_offsets import decouple
except ImportError:
    decouple=None


@unittest.skipUnless(decouple,"requires scipy and cv2")
class TestOffsets(unittest.TestCase):
    def test_shared_motion_cancels(self):
        rng=np.random.default_rng(764)
        x=np.tile([-4.,-3.,3.,4.],(60,1))+rng.uniform(-.1,.1,size=(60,4))
        y=x+rng.normal(size=(60,1))
        v=decouple(x)
        moved=decouple(y)
        self.assertAlmostEqual(v.size,moved.size)
        self.assertAlmostEqual(v.gap,moved.gap)
        self.assertGreater(moved.scatter,v.scatter)
        self.assertAlmostEqual(decouple(y+2.).center-moved.center,2.)
        self.assertAlmostEqual(decouple(-y[:,::-1]).size,v.size)

    def test_malformed_intervals(self):
        with self.assertRaises(ValueError):
            decouple(np.array([[1.,2.,1.,3.],[1.,2.,3.,4.]]))
