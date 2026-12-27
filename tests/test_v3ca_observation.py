import unittest
import numpy as np
from experiments.v3ca_observation import object_test,probes,lifted,source,check_edges


class TestObjectSupport(unittest.TestCase):
    def test_count_once_and_perfect(self):
        z=np.full((17,17),2.)
        z[4:13,8]=1.
        ids,links,n,t=object_test(z,z==1.,3)
        self.assertEqual(n,9)
        self.assertGreater(len(ids),n)
        I=np.eye(4)
        K=np.array([[30.,0,8],[0,30.,8],[0,0,1]])
        record=probes(z,ids,links,n,K,I,[z,z],K,[I,I])
        self.assertTrue(all(x==9 for x in record.values()))
        half=probes(z,ids,links,n,K,I,[z],K,[I])
        self.assertEqual(half["two_frames"],0)
        self.assertEqual(half["strict_shape"],9)

    def test_no_fictitious_joint_view(self):
        z=np.full((17,17),2.)
        z[5:12,8]=1.
        ids,links,n,t=object_test(z,z==1.,3)
        K=np.eye(3)
        I=np.eye(4)
        front=np.where(z==1.,z,0.)
        rear=np.where(z!=1.,z,0.)
        obs=probes(z,ids,links,n,K,I,[front,rear],K,[I,I])
        self.assertEqual(obs["all_mixed"],n)
        self.assertEqual(obs["strict_shape"],0)
        self.assertEqual(obs["joint_depth"],0)

    def test_round_trip_rotation_and_missing(self):
        K=np.array([[20.,0,11],[0,20.,11],[0,0,1]])
        X=np.eye(4)
        X[:3,3]=[.1,-.2,1.6]
        X[:2,:2]=[[0,-1],[1,0]]
        z=np.full((23,23),1.)
        z[:,11]=.5
        ids,links,n,t=object_test(z,z<1.,3)
        points=lifted(ids,t,K,X,23)
        d,err,unique=source(points,z,K,X,X,K,ids,23)
        self.assertTrue(unique.all())
        np.testing.assert_allclose(d,t)
        self.assertTrue(np.all(err<1.e-10))
        self.assertTrue(check_edges(t,d).all())
        wrong=z*0.
        self.assertFalse(check_edges(t,source(points,wrong,K,X,X,K,ids,23)[0]).any())


if __name__=="__main__":
    unittest.main()
