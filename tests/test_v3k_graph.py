import unittest
import numpy as np
from splatgain.v3k_attitude import orient,integrate,walls,yaw_correction
from splatgain.v3k_graph import optimise,system,bridge_consensus,measured_edge,ry,pivot,constrained
from experiments.v3k_sensors import inertial
import struct


class Geometry(unittest.TestCase):
    def test_yaw_remains_anchored_at_a_distant_match(self):
        from scipy.spatial.transform import Rotation
        src=np.eye(4)
        src[2,3]=48.
        dst=src.copy()
        dst[:3,:3]=Rotation.from_rotvec([.02,.07,.01]).as_matrix()
        dst[1,3]=.03
        u=constrained(dst@np.linalg.inv(src))
        self.assertGreater(abs((u@src)[1,3]-dst[1,3]),.8)
        far=dst.copy()
        far[1,3]+=1.
        T=pivot([(dst,src,22),(dst,src,17),(far,src,12)])
        np.testing.assert_allclose((T@src)[:3,3],dst[:3,3],atol=1.e-8)
        np.testing.assert_allclose(T[1,:3],[0.,1.,0.])

    def test_frame_clock_and_axis(self):
        b=bytearray(348)
        name=b'camera_accel_gyro_optical_frame\0'
        struct.pack_into('<III',b,4,101,22,len(name))
        b[16:16+len(name)]=name
        struct.pack_into('<3d',b,156,1,2,3)
        struct.pack_into('<3d',b,252,4,5,6)
        self.assertEqual(inertial(b),(101000000022,1.,2.,3.,4.,5.,6.))
        t=np.arange(50)*5000000
        np.testing.assert_allclose(integrate(t,np.ones((50,3)),t[::2]),.01)
        with self.assertRaises(ValueError):
            integrate(t[::8],np.ones((7,3)),t[:2])
        np.testing.assert_allclose(orient(np.array([1.,0.,0.]),np.array([0.,1.,0.]))@[1,0,0],[0,1,0],atol=1.e-8)

    def test_reject_unobserved_axes(self):
        with self.assertRaises(ValueError):yaw_correction(np.arange(12),np.zeros((12,3)),12)
        K=np.array([[500.,0,320],[0,500.,240],[0,0,1.]])
        summary=walls(np.full((480,640),2.),K,ry(.18))
        self.assertGreater(summary[0],1000)
        self.assertAlmostEqual(np.arctan2(summary[2],summary[1])/4,.18,places=6)

    def test_no_forced_zero_and_single_frame_rejected(self):
        poses={i:np.eye(4) for i in range(10)}
        gap=np.eye(4)
        gap[0,3]=.3
        bad=np.eye(4)
        bad[0,3]=2.
        votes=[(i,9-i,gap,50) for i in range(5)]+[(0,9,bad,500)]
        M,rec=bridge_consensus(poses,0,9,votes)
        self.assertEqual(rec['support'],5)
        np.testing.assert_allclose(M,gap)
        self.assertIsNone(bridge_consensus(poses,0,9,[votes[0]]*8)[0])
        self.assertIsNone(bridge_consensus(poses,0,9,votes+[(i,i+2,bad,40) for i in range(2)]+[(1,9,np.eye(4),1)]*3)[0])

    def test_graph_jacobian(self):
        P=np.stack([np.eye(4)]*3)
        P[1,0,3]=1;P[2,2,3]=2
        e=(np.array([0,1]),np.array([1,2]),np.array([[1.,0,0,0],[-1.,0,2,.1]]),np.zeros(2,bool))
        x=np.zeros((3,4));x[1,3]=.2
        d=np.zeros_like(x);d[1]=[.12,.02,.1,.3]
        def call(v):return system(P,e,v,np.ones((2,4)))
        J=call(x)[0]
        expected=(call(x+d*1.e-6)[1]-call(x-d*1.e-6)[1])/2.e-6
        np.testing.assert_allclose(J@d.ravel(),expected,atol=1.e-8)
        z=measured_edge(P[1],P[2],np.linalg.solve(P[1],P[2]))
        Q,_=optimise(P,[(0,1,e[2][0],0),(1,2,z,1)])
        np.testing.assert_allclose(Q,P,atol=1.e-8)
