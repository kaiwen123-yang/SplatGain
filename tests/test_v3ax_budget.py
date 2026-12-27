import os
import unittest
import numpy as np
from splatgain.v3ax_budget import capacity, objective,select_bytes, projected
from splatgain.v3x_compact import pack,unpack


class LowerBound(unittest.TestCase):
    def test_pointwise_lower_bound_and_diminishing_returns(self):
        rng=np.random.default_rng(123)
        for _ in range(512):
            x=rng.random((7,5))
            mask=rng.random(x.shape)>.4
            h,f=x*mask,x*(~mask)
            w=rng.uniform(.1,5.,5)
            a,b=[0,1],[0,1,2,3]
            pay=lambda g:objective(h,f,w,g)
            records=[pay(s) for s in (a,b,a+[5],b+[5])]
            for bound,true in records:
                self.assertLessEqual(bound,true+1.e-12)
            self.assertGreaterEqual(records[2][0]-records[0][0]+1.e-12,records[3][0]-records[1][0])

    def test_exact_optical_hit_can_lack_diminishing_returns(self):
        # Once a foreground obstruction is present another one has a milder negative effect.
        h=np.array([[.9],[0.],[0.]])
        f=np.array([[0.],[.9],[.9]])
        a,b,c=[objective(h,f,np.ones(1),s) for s in ([0],[0,1],[0,1,2])]
        self.assertLess(b[1]-a[1],c[1]-b[1])
        self.assertAlmostEqual(b[0]-a[0],c[0]-b[0])

    def test_packet_restriction_does_not_move_survivors(self):
        x=np.zeros((100,14),np.float32)
        x[:,0]=np.linspace(-1.,1.,len(x))
        x[:,3]=1.
        x[:,7:10]=(.01,.01,.002)
        x[:,10:]=.73
        blob=pack(x)
        self.assertEqual(capacity(72+7*16+15),7)
        k=np.array([5,71,9])
        a=select_bytes(blob,k)
        self.assertEqual(len(a),72+3*16)
        np.testing.assert_array_equal(unpack(a),unpack(blob)[np.sort(k)])
        b=select_bytes(blob,k,scale=1.5)
        np.testing.assert_array_equal(unpack(a)[:,:7],unpack(b)[:,:7])
        for bad in ([],[-1],[100],[1,1],[1.2]):
            with self.assertRaises(ValueError):
                select_bytes(blob,bad)
        with self.assertRaises(ValueError):
            capacity(87)


@unittest.skipUnless(os.environ.get("SG_SELECTION_TEST"),"needs OpenMP selection library")
class ActualSolver(unittest.TestCase):
    def setUp(self):
        import sg_ray_selection
        self.lib=sg_ray_selection

    def test_heap_exactly_matches_dense_greedy(self):
        g=np.random.default_rng(490)
        for case in range(512):
            n=g.integers(3,45)
            m=g.integers(2,30)
            h=g.random((n,m)).astype("f").astype("d")
            cost=g.uniform(.01,3.,n)
            w=g.integers(1,5,m).astype("d")
            k=int(g.integers(1,n))
            chosen,value,*_=self.lib.reference(h,cost,w,k,False)
            lookup=np.ones(m)
            result=[]
            for _ in range(k):
                delta=h@(w*lookup)-cost
                delta[result]=-np.inf
                j=np.argmax(delta)
                result.append(j)
                lookup*=1.-h[j]
            np.testing.assert_array_equal(chosen,result)
            self.assertAlmostEqual(value,w@(1.-lookup)-cost[chosen].sum(),places=8)
        ids=self.lib.reference(np.ones((4,5)),np.ones(4),np.ones(5),3,False)[0]
        np.testing.assert_array_equal(ids,[0,1,2])

    def test_projected_occlusion_and_different_worker_counts(self):
        g=np.zeros((4,14),np.float64)
        g[:,3]=1.
        g[:,2]=[1.,2.,2.,3.]
        g[:,10]=[.9,.55,.9,.7]
        g[:,7:10]=[.01,.01,.002]
        z=np.zeros((2,120,160))
        z[:,52,74]=2.
        T=np.repeat(np.eye(4)[None],2,axis=0)
        K=np.array([[100.,0.,74.],[0.,100.,52.],[0.,0.,1.]])
        w=(z>0).astype(float)
        out=projected(self.lib,g,T,K,z,w,3,workers=1)
        result=projected(self.lib,g,T,K,z,w,3,workers=3)
        for x,y in zip(out[:3],result[:3],strict=True):
            np.testing.assert_array_equal(x[0],y[0])
            self.assertEqual(x[1],y[1])
        self.assertEqual(out[3],4)
        np.testing.assert_array_equal(out[2][0],[2,1,3])
        self.assertAlmostEqual(out[2][1],2.*(1.-.45*.1),places=6)
        self.assertAlmostEqual(out[4],1.8)
