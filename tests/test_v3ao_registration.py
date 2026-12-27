import unittest
import numpy as np

try:
    from scipy.spatial.transform import Rotation
    from splatgain.v3ao_registration import Matches, transform, precision, solution, admit, rotate_field
except ImportError:
    Rotation = None


@unittest.skipUnless(Rotation, "requires scipy")
class RecentPose(unittest.TestCase):
    def test_minimum_cost(self):
        rng = np.random.default_rng(719)
        n = 1024
        a,b,r = rng.normal(size=(3,n,3))
        s = rng.uniform(.008,.04,n)
        W = precision(a,b,s,shared=True)
        A = np.stack((a,-b),axis=2)
        # Solve the two-variable inner minimization independently.
        v = -np.linalg.solve(A.transpose(0,2,1)@A+.16*np.eye(2),
                              A.transpose(0,2,1)@r[:,:,None])
        val = np.square(r+(A@v)[:,:,0]).sum(1)/(.4*s)**2 + np.square(v).sum((1,2))/s**2
        np.testing.assert_allclose(val,np.einsum("bi,bij,bj->b",r,W,r),rtol=1.e-10)

    def test_rigid_and_outliers(self):
        rng = np.random.default_rng(432)
        xyz = rng.uniform(-1.,1.,(192,3))+np.array([0.,0.,2.])
        T = np.eye(4)
        T[:3,:3] = Rotation.from_rotvec([.003,.007,-.005]).as_matrix()
        T[:3,3] = [.028, .005, -.006]
        y = transform(xyz,T)
        ray = xyz/xyz[:,2:]
        data = Matches(xyz, y.copy(),ray,ray,np.full(len(y),.018),np.arange(len(y))//8)
        fit, hold = data.take(data.frame%3!=0),data.take(data.frame%3==0)
        fit.old[::8] += np.array([.3,-.4,.5])
        for method in (True,False):
            pose = solution(fit,shared=method)
            np.testing.assert_allclose(pose,T,atol=.0015)
            self.assertTrue(admit(hold,pose)[0])
            self.assertFalse(admit(hold,np.linalg.inv(pose))[0])
        self.assertFalse(admit(hold.take(hold.frame==0),T)[0])
        self.assertFalse(admit(hold,np.eye(4))[0])

    def test_common_motion_and_no_extra_color(self):
        T = np.eye(4)
        T[:3,:3] = Rotation.from_rotvec([.1,.07,-.04]).as_matrix()
        T[:3,3] = [.1,.01,.05]
        g = np.ones((5,14))
        g[:,3:7] = [1.,0.,0.,0.]
        h = rotate_field(g,T)
        np.testing.assert_allclose(transform(h[:,:3], np.linalg.inv(T)),g[:,:3])
        np.testing.assert_array_equal(g[:,7:],h[:,7:])
        np.testing.assert_allclose(Rotation.from_quat(h[0,[4,5,6,3]]).as_matrix(),T[:3,:3])
