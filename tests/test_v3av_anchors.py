import unittest
import numpy as np
try:
    from scipy.spatial.transform import Rotation
except ImportError:
    Rotation = None


@unittest.skipUnless(Rotation,"requires scipy")
class EarlierVotes(unittest.TestCase):
    def setUp(self):
        from splatgain.v3av_anchors import combine,select,Vote
        self.combine,self.select,self.vote = combine,select,Vote

    def at(self,x,a=0.):
        v=np.eye(4)
        v[0,3]=x
        v[:3,:3]=Rotation.from_rotvec([a,0.,0.]).as_matrix()
        return v

    def test_recovery_requires_support_from_different_anchors(self):
        x = self.vote(5,self.at(1.),1.)
        y = self.vote(7,self.at(1.01),1.)
        z = self.vote(9,self.at(1.2),.8)
        self.assertIsNone(self.combine([x,z])[0])
        t,n,_ = self.combine([x,y,z])
        self.assertEqual(n,2)
        self.assertAlmostEqual(t[0,3],1.005,delta=.001)
        with self.assertRaises(ValueError):
            self.combine([x,x])

    def test_world_change_and_prior_rejection(self):
        prior=self.at(.10)
        distant=[self.vote(i,self.at(.26),1.) for i in range(2)]
        np.testing.assert_array_equal(self.combine(distant,prior)[0],prior)
        transform=self.at(5.,.45)
        near=[self.vote(i,self.at(.11+.001*i,.003*i),.9) for i in range(4)]
        got=self.combine(near,prior)[0]
        moved=[self.vote(q.source,transform@q.pose,q.weight) for q in near]
        np.testing.assert_allclose(self.combine(moved,transform@prior)[0],transform@got,atol=1.e-11)

    def test_only_previous_distinct_frames(self):
        keys=list(range(0,120,8))
        out=self.select(keys,np.ones(len(keys)),120)
        self.assertEqual(len(out),6)
        self.assertEqual(out[:2],[112,104])
        self.assertEqual(len(set(out)),len(out))
        with self.assertRaises(ValueError):
            self.select(keys,np.ones(len(keys)),112)
