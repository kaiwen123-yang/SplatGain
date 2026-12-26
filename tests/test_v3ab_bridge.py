import unittest
import numpy as np
try:
    import cv2
    from splatgain.v3ab_bridge import Visible,metric_pnp,link
except ImportError:
    cv2 = None


@unittest.skipUnless(cv2 is not None,"OpenCV required")
class BridgeTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        cv2.setRNGSeed(11)
        self.K = np.array([[320.,0.,164.],[0.,320.,101.],[0.,0.,1.]])
        self.gray = np.zeros((210,338),"u1")
        self.depth = np.ones_like(self.gray,dtype="f")*2.
        self.view = Visible(self.gray,self.depth,self.K)
        v,u = np.mgrid[12:192:12,10:318:12]
        self.x = np.c_[u.ravel(),v.ravel()].astype(float)

    def test_metric_direction_and_outliers(self):
        y = self.x+[4.,-2.]
        y[:25] += 15.
        T,info = metric_pnp(self.view,self.view,(self.x,y))
        np.testing.assert_allclose(T[:3,3],[.025,-.0125,0],atol=1.e-5)
        self.assertGreater(info["supported"],200)

    def test_contradiction_and_degeneracy(self):
        wrong = Visible(self.gray,self.depth+1.,self.K)
        self.assertIsNone(metric_pnp(self.view,wrong,(self.x,self.x)))
        self.assertIsNone(metric_pnp(self.view,self.view,(self.x[:20],self.x[:20])))
        self.assertIsNone(link(self.view,self.view,"flow"))
        self.assertIsNone(link(self.view,self.view,"sift"))
