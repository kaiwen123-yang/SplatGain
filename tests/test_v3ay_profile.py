import os
import unittest
import numpy as np
try:
    from scipy.spatial.transform import Rotation
    from splatgain.v3ay_profile import eliminate,odometry,fit,Evidence
except ImportError:
    Rotation=None


@unittest.skipUnless(Rotation,"requires scipy")
class CommonErrors(unittest.TestCase):
    def test_eliminate_offsets_against_direct_fits(self):
        g=np.random.default_rng(219)
        x=g.normal(size=(256,34,13))
        W=x.transpose(0,2,1)@x
        v=g.normal(size=(256,13,1))
        s=.1
        out=eliminate(W,s)
        for i in range(len(v)):
            A=x[i,:,:3]
            target=x[i]@v[i]
            q=np.linalg.lstsq(np.vstack([A,np.eye(3)/s]),-np.vstack([target,np.zeros((3,1))]),rcond=None)[0]
            expected=np.square(target+A@q).sum()+np.square(q/s).sum()
            self.assertAlmostEqual((v[i].T@out[i]@v[i]).item(),expected,places=7)
        self.assertTrue(np.array_equal(eliminate(W,0.),W))
        with self.assertRaises(ValueError):
            eliminate(W,-.1)

    def test_relative_prior_ignores_a_common_world_transform(self):
        p=np.tile(np.eye(4),(12,1,1))
        p[:,0,3]=np.linspace(-.5,.7,12)
        q=np.eye(4)
        q[:3,:3]=Rotation.from_rotvec([.25,.01,-.39]).as_matrix()
        q[:3,3]=[.8,-.3,1.]
        self.assertLess(float(odometry(q@p,p,1.)[:,12,12].max()),1.e-20)


@unittest.skipUnless(Rotation and os.environ.get("SG_PROFILE_TEST"),"needs geometry extension")
class PhysicalPairs(unittest.TestCase):
    def setUp(self):
        import sg_profile_pairs
        self.lib=sg_profile_pairs

    def test_point_derivatives_and_anisotropic_metric(self):
        rng=np.random.default_rng(129)
        P=np.tile(np.eye(4),(2,1,1))
        P[:,:3,:3]=Rotation.from_rotvec(rng.normal(0.,.1,(2,3))).as_matrix()
        P[:,:3,3]=rng.normal(0.,.01,(2,3))
        pairs=np.array([[0,1]],dtype="<i8")
        offsets=np.array([0,64],dtype="<i8")
        a,b=[rng.normal(size=(64,3))*.08+np.array([0.,0.,1.]) for _ in (0,1)]
        def placed(T,x):
            return x@T[:3,:3].T+T[:3,3]
        p,q=placed(P[0],a),placed(P[1],b)
        result=np.empty((64,3,13))
        result[:,:,12]=p-q
        eps=1.e-6
        for j in range(12):
            def move(dt):
                v=np.zeros(6)
                v[j%6]=dt
                R=Rotation.from_rotvec(v[3:]).as_matrix()
                return (p@R.T+v[:3])-q if j<6 else p-(q@R.T+v[:3])
            result[:,:,j]=(move(eps)-move(-eps))/(2*eps)
        for profile in (True,False):
            ra=(p-P[0,:3,3])/a[:,2:3]
            rb=(q-P[1,:3,3])/b[:,2:3]
            U=np.stack([ra*(.008+.0025*a[:,2:3]**2),-rb*(.008+.0025*b[:,2:3]**2)],2)
            sigma=(.0015+.0015*a[:,2])**2+(.0015+.0015*b[:,2])**2
            W=np.linalg.inv(sigma[:,None,None]*np.eye(3)+float(profile)*(U@U.transpose(0,2,1)))
            target=(result.transpose(0,2,1)@W@result).sum(0)
            real=self.lib.build(P,pairs,offsets,a,b,profile,2)[0]
            np.testing.assert_allclose(real,target,atol=.0003,rtol=1.e-8)

    def test_known_motion_and_profiled_step_decrease(self):
        rng=np.random.default_rng(54)
        P=np.tile(np.eye(4),(5,1,1))
        P[:,0,3]=np.arange(5)*.05
        ix=np.array([[i,j] for i in range(5) for j in range(i+1,5)],dtype="<i8")
        cloud=rng.normal(0,.2,(10,40,3))+np.array([0.,0.,1.5])
        a,b=[(cloud-P[ix[:,k],None,:3,3]).reshape(-1,3) for k in (0,1)]
        support=Evidence(ix,np.arange(0,401,40,dtype="<i8"),a,b,np.ones(10))
        initial=P.copy()
        initial[1:,0,3]+=[.03,-.02,.05,-.05]
        revised,h=fit(self.lib,initial,support,prior=.01,threads=2,rounds=7)
        # A nonzero prior is centred on the deliberately corrupted initial trajectory.
        # Keep its measurable bias distinct from the unregularized recovery check.
        from splatgain.v3ay_profile import factor_matrices,reweight
        def regularized(T):
            blocks,count=factor_matrices(self.lib,T,support,True,1)
            matches=reweight(eliminate(blocks,.004),count,h[-1]["radius"])[1]
            return matches+odometry(T,initial,.01)[:,12,12].sum()
        self.assertLess(regularized(revised),min(regularized(initial),regularized(P)))
        err=np.linalg.norm(revised-P)
        self.assertLess(err,.1*np.linalg.norm(initial-P))
        self.assertLess(np.linalg.norm(revised[:,:3,3]-P[:,:3,3],axis=1).max(),.004)
        self.assertTrue(all(r["after"]<=r["before"] for r in h))
        np.testing.assert_array_equal(revised[0],initial[0])
        clean,h2=fit(self.lib,initial,support,prior=1.e-8,threads=1,rounds=7)
        self.assertLess(np.linalg.norm(clean-P),1.e-7)
        self.assertTrue(all(r["after"]<=r["before"] for r in h2))
        np.testing.assert_array_equal(clean[0],initial[0])
