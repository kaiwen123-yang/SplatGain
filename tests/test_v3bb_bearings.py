"""Direct residual and directional checks on matched and one-sided camera measurements."""
import os
import unittest
import numpy as np

try:
    from scipy.spatial.transform import Rotation
except ImportError:
    Rotation=None


@unittest.skipUnless(Rotation and os.environ.get("SG_BEARING_TEST"),"requires the bearing extension")
class TestObservations(unittest.TestCase):
    def setUp(self):
        import sg_bearings
        self.lib=sg_bearings
        rng=np.random.default_rng(76)
        self.p=np.tile(np.eye(4),(2,1,1))
        self.p[:,:3,:3]=Rotation.from_rotvec(rng.normal(0.,.035,(2,3))).as_matrix()
        self.p[:,:3,3]=rng.normal(0.,.049,(2,3))
        pts=rng.uniform([-.4,-.25,1.],[.4,.25,3.],(97,3))
        projected=[]
        for t in self.p:
            cam=(pts-t[:3,3])@t[:3,:3]
            projected.append(np.c_[cam[:,:2]/cam[:,2:]+rng.normal(0.,.001,(len(pts),2)),
                                   cam[:,2]+rng.normal(0.,.01,len(pts))])
        self.z=np.stack(projected,axis=1)
        self.z[::3,0,2]=0.
        self.z[1::3,1,2]=0.
        self.d=rng.uniform(.001,.004,len(pts))
        self.pair=np.array([[0,1]],dtype="<i8")
        self.k=np.array([0,len(self.z)],dtype="<i8")

    def calc(self,pose,*,scale=1.,k=3.,corrected=True):
        return self.lib.normal(pose,self.pair,self.k,self.z,self.d,scale,k,corrected,1)[0]

    def test_direct_solution(self):
        # Solve a tall five-row system directly, without using the native inverse.
        for scale in (.25,1.,3.):
            result=[]
            for m,sd in zip(self.z,self.d,strict=True):
                x=np.c_[m[:,:2],np.ones(2)]
                q=np.einsum("nij,nj->ni",self.p[:,:3,:3],x)
                A=np.r_[np.stack([q[0],-q[1]],1)/sd,
                        np.diag((m[:,2]>0.)/(scale*(.003+.002*m[:,2]**2)))]
                b=np.r_[(self.p[1,:3,3]-self.p[0,:3,3])/sd,
                        m[:,2]/(scale*(.003+.002*m[:,2]**2))]
                z,*_=np.linalg.lstsq(A,b,rcond=None)
                result.append(float(np.square(A@z-b).sum()))
            self.assertAlmostEqual(self.calc(self.p,scale=scale,k=0.)[-1,-1],sum(result),places=6)
            self.assertAlmostEqual(self.calc(self.p,scale=scale)[-1,-1],
                                   9.*np.log1p(np.array(result)/9.).sum(),places=6)

    def test_profiled_derivative_and_coordinate_frame(self):
        for k in (0.,3.):
            def value(q):
                return self.calc(q,k=k)[-1,-1]
            m=self.calc(self.p,k=k)
            self.assertLess(abs(m-m.T).max(),1.e-6)
            self.assertGreater(np.linalg.eigvalsh(m[:12,:12]).min(),-1.e-5)
            def loss(i,t):
                q=self.p.copy()
                move=np.eye(4)
                v=np.eye(12)[i].reshape(2,6)[i//6]*t
                move[:3,:3]=Rotation.from_rotvec(v[3:]).as_matrix()
                move[:3,3]=v[:3]
                q[i//6]=move@q[i//6]
                return value(q)
            eps=1.e-7
            d=np.array([(loss(i,eps)-loss(i,-eps))/(2*eps) for i in range(12)])
            np.testing.assert_allclose(d,2.*m[:12,12],rtol=2.e-6,atol=1.e-3)
            # Exchanging both observations reverses the camera roles.
            self.z=self.z[:,::-1].copy()
            reverse=self.calc(self.p[::-1].copy(),k=k)
            reverse=reverse[np.ix_([*range(6,12),*range(6),12],[*range(6,12),*range(6),12])]
            np.testing.assert_allclose(m,reverse,rtol=1.e-8,atol=1.e-6)
            self.z=self.z[:,::-1].copy()
            H=np.eye(4)
            H[:3,:3]=Rotation.from_rotvec([.3,.2,-.61]).as_matrix()
            H[:3,3]=[-.2,1.,.5]
            self.assertAlmostEqual(value(self.p),value(H@self.p),places=6)

    def test_missing_depth_and_bad_endpoints(self):
        self.z[0,:,2]=0.
        with self.assertRaises(ValueError):
            self.calc(self.p)
        self.z[0,1,2]=1.
        self.pair[0,1]=2
        with self.assertRaises(ValueError):
            self.calc(self.p)

    def test_gap_does_not_have_a_fake_depth(self):
        self.z=np.array([[[0.,.1,2.],[0.,.1,0.]]])
        self.d=np.array([.001])
        self.k[1]=1
        p=np.tile(np.eye(4),(2,1,1))
        for shift in [-.12,.62,1.]:
            p[1,:3,3]=np.array([0.,.1,1.])*shift
            self.assertLess(self.calc(p)[-1,-1],1.e-6)
        p[1,0,3]=.01
        self.assertGreater(self.calc(p)[-1,-1],5.)

    def test_three_dimensional_motion_with_mixed_observations(self):
        from splatgain.v3bb_bearings import Tracks,iterate
        rng=np.random.default_rng(66)
        truth=np.tile(np.eye(4),(4,1,1))
        truth[:,0,3]=np.arange(4)*.055
        truth[:,:3,:3]=Rotation.from_rotvec(np.c_[np.arange(4)*.02,np.zeros((4,2))]).as_matrix()
        init=truth.copy()
        init[1:,:3,3]+=rng.normal(0.,.025,(3,3))
        xyz=rng.uniform([-.55,-.4,.85],[.4,.6,2.],(90,3))
        ij=np.array([[i,j] for i in range(4) for j in range(i+1,4)],dtype="<i8")
        def project(q):
            X=(xyz-q[:3,3])@q[:3,:3]
            return np.c_[X[:,:2]/X[:,2:],X[:,2]]
        z=np.concatenate([np.stack([project(truth[i]),project(truth[j])],axis=1) for i,j in ij])
        z[2::4,0,2]=0.
        z[1::4,1,2]=0.
        graph=Tracks(ij,np.arange(len(ij)+1,dtype="<i8")*90,z,np.full(len(z),.001),np.ones(len(ij)))
        full=graph.subset((z[:,:,2]>0).all(1))
        self.assertEqual(len(full.sigma),len(z)//2)
        repeated=Tracks.concat(full,full)
        np.testing.assert_array_equal(repeated.offsets,np.arange(2*len(ij)+1)*45)
        for g in (graph,full,repeated):
            fitted,logs=iterate(self.lib,init,g,prior=.0001)
            self.assertTrue(np.array_equal(init[0],fitted[0]))
            self.assertLess(np.max(np.abs(fitted-truth)),1.e-5)
            self.assertTrue(all(r["before"]>=r["after"] for r in logs))
        with self.assertRaises(ValueError):
            graph.subset(np.zeros(len(z),bool))
