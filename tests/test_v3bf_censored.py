import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
try:
    import cv2
    from splatgain.v3bf_censored import observed,extract,write,load
except ImportError:
    cv2=None


@unittest.skipUnless(cv2,"requires OpenCV")
class GapEvidence(unittest.TestCase):
    def test_gaps_are_intervals(self):
        z=np.array([[3.,0.,0.,1.,1.,0.,2.,4.]])
        np.testing.assert_array_equal(observed(z,max_gap=2),[[0,0,3,4,6]])
        self.assertEqual(len(observed(z,max_gap=1)),0)
        for value in (0.,.8,1.):
            p=z.copy()
            p[0,0]=value
            self.assertEqual(len(observed(p,max_gap=4)),0)
        # No jump through an intervening closer surface.
        z[0,1]=.87
        self.assertFalse(any(q[2]==3 for q in observed(z,max_gap=6)))

    def test_serialization_and_dimension(self):
        z=np.full((42,50),3.)
        z[3:-3,20:22]=1.
        z[:,18:20]=0.
        frame=extract(z,np.full((42,50,3),.4),np.array([[80.,0.,25.],[0.,80.,21.],[0.,0.,1.]]),
                      np.eye(4),1)
        self.assertEqual(len(frame),1)
        q=frame[0]
        self.assertTrue(np.allclose(q.rays[:,0,0],(17.-25.)/80.))
        with TemporaryDirectory() as root:
            file=Path(root)/"rays.npz"
            for items in ([],frame):
                write(file,items)
                restored=load(file)
                self.assertEqual(len(restored),len(items))
                for a,b in zip(items,restored,strict=True):
                    for k,v in vars(a).items():
                        np.testing.assert_array_equal(v,getattr(b,k))

    def test_no_wrap_between_rows(self):
        self.assertFalse(len(observed(np.array([[3.,3.,3.],[1.,3.,3.]]))))
        self.assertFalse(len(observed(np.zeros((2,8)))))
