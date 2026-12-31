import unittest
import numpy as np

from splatgain.v8_surface import points,cells,compare


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[50.,0,3.5],[0,50.,3.5],[0,0,1.]])
        self.z = np.full((7,7),2.)
        self.use = np.ones_like(self.z,dtype=bool)

    def view(self,z,j=0,T=None):
        return points(z,self.z,self.use,self.K,np.eye(4) if T is None else T,j,1)

    def test_half_pixel_and_missing(self):
        T=np.eye(4)
        T[:3,3]=[1.,3.,-1.]
        a=self.view(self.z,0,T)
        np.testing.assert_allclose(a[24,:6],[1,3,1,0,0,1],atol=1.e-10)
        np.testing.assert_allclose(a[25,:3],[1.04,3,1])
        one=self.z.copy()
        one[3,3]=0.
        info=compare(cells(self.view(self.z)),cells(self.view(one)))
        self.assertEqual((info["ref_total"],info["pred_total"],info["ref_2"]),(49,48,48))
        self.assertEqual((info["normal_ref"],info["normal_match"]),(25,20))
        self.assertAlmostEqual(info["normal_sum"],20.)

    def test_far_foreground_needs_different_views(self):
        measured=cells(self.view(self.z))
        for i in (0,1,2,3,9):
            p=cells(np.concatenate([self.view(self.z-.5,j) for j in (0,i)]))
            q=compare(measured,p)
            self.assertEqual(q["far_front"],49 if i>=3 else 0)
            self.assertEqual(q["ref_10"],0)
            self.assertAlmostEqual(q["pred_cap_m"],.30*49)

    def test_address_sign_and_repeat(self):
        s=np.zeros((4,8))
        s[:,0]=[-.001,.001,.019,-.021]
        s[:,6]=[10,1,4,0]
        x=cells(s)
        np.testing.assert_allclose(x.xyz[:,0],[-.021,-.001,.01])
        self.assertEqual(x.repeat.tolist(),[False,False,True])
        self.assertFalse(x.front.any())

    def test_reject_out_of_bounds(self):
        self.assertRaises(ValueError,cells,np.zeros((0,8)))
        self.assertRaises(ValueError,cells,np.full((5,8),1.e6))
        z=self.z.copy()
        z[0,0]=np.nan
        self.assertRaises(ValueError,self.view,z)
