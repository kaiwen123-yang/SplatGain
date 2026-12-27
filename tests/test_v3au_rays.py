from itertools import product
import os
import unittest
import numpy as np
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None,"requires PyTorch")
class RayPreferences(unittest.TestCase):
    def example(self):
        from splatgain.v3au_rays import Packet
        gen = torch.Generator().manual_seed(77)
        tau = torch.rand((4,2,9),generator=gen,dtype=torch.float64)*1.7
        survival = (-tau.cumsum(1)).exp()
        q = Packet(torch.tensor([0,0,0,1]),torch.tensor([0,1,2,1]),survival,torch.tensor([2.,3.,1.]),3,1)
        p = torch.randn((3,9),generator=gen,dtype=torch.float64).softmax(-1)
        return q,p

    def test_all_joint_assignments_against_enumeration(self):
        from splatgain.v3au_rays import exchange,expectation
        q,p = self.example()
        result, mass = exchange(q,p)
        got = expectation(q,p)
        ref = torch.zeros_like(got)
        alt = torch.zeros_like(result)
        # Directly sum every one of 9^3 assignments, with AND without the selected tile.
        for v in product(range(9),repeat=3):
            pr = p[torch.arange(3),torch.tensor(v)]
            a,b = q.survival[:3][torch.arange(3),:,torch.tensor(v)].prod(0)
            c,d = q.survival[3,:,v[1]]
            ref[0] += pr.prod()*torch.stack((1.-a,a-b,b))
            ref[1] += pr.prod()*torch.stack((1.-c,c-d,d))
            ref[2,2] += pr.prod()
            for i in range(3):
                other = pr[(torch.arange(3)!=i)].prod()
                alt[i,:,v[i]] += other*2.*torch.stack((a,b))
                if i==1:
                    alt[i,:,v[i]] += other*3.*torch.stack((c,d))
        oracle = (alt-alt[:,:,:1])/(mass[:,None,None]+8.)
        torch.testing.assert_close(ref,got,atol=2.e-12,rtol=1.e-12)
        torch.testing.assert_close(oracle,result,atol=2.e-12,rtol=1.e-12)

    def test_no_double_count_self_and_gradients(self):
        from splatgain.v3au_rays import exchange
        q,p = self.example()
        z = p.log().requires_grad_()
        d = exchange(q,z.softmax(1))[0]
        g, = torch.autograd.grad(d[1,0,7],z)
        self.assertLess(float(g[1].abs().max()),1.e-12)
        self.assertGreater(float(g[[0,2]].abs().max()),1.e-7)
        f = lambda s: exchange(q,s.softmax(1))[0].square().sum()
        self.assertTrue(torch.autograd.gradcheck(f,(z,),eps=1.e-5,atol=1.e-7))

    def test_competing_support_can_reverse_the_action(self):
        from splatgain.v3au_rays import Packet,exchange
        # Removing a false near blocker also erases part of the valid band.
        # A second tile can replace this support or be absent.
        a = torch.ones((2,2,9),dtype=torch.float64)
        a[0,0,0],a[0,1,0] = .7,.07
        a[1,1,1] = .01
        sample = Packet(torch.tensor([0,0]),torch.tensor([0,1]),a,torch.ones(1),2,1)
        p = torch.zeros((2,9),dtype=torch.float64)
        p[:,0] = 1.
        def delta(p):
            c = exchange(sample,p)[0][0,:,1]
            return float(c[0]-c[1])
        self.assertLess(delta(p),0.)
        p[1,0],p[1,1] = 0.,1.
        self.assertGreater(delta(p),0.)

    def test_numerical_stability_and_dimensions(self):
        from splatgain.v3au_rays import exchange,expectation
        q,p = self.example()
        q.survival.zero_()
        self.assertTrue(torch.isfinite(exchange(q,p)[0]).all())
        self.assertTrue(torch.isfinite(expectation(q,p)).all())
        with self.assertRaises(ValueError):
            exchange(q,p[:-1])


@unittest.skipUnless(os.environ.get("SG_RAY_TEST") and torch is not None,"needs built ray table")
class PhysicalRay(unittest.TestCase):
    def setUp(self):
        import sg_ray_support
        self.lib = sg_ray_support
        self.K = np.array([[120.,0.,75.],[0.,120.,50.],[0.,0.,1.]])
        self.P = np.repeat(np.eye(4)[None],3,axis=0)
        self.depth = np.zeros((3,19200))
        self.depth[0,8075] = 2.
        self.ids = np.full_like(self.depth,-1,dtype="i4")
        self.ids[0,8075] = 0
        self.views = np.array([[1,2],[0,2],[0,1]],dtype="i4")
        self.field = np.array([[0.,0.,1.,0.,0.,1.,.01,.5],
                               [0.,0.,1.,0.,0.,1.,.01,.4],
                               [0.,0.,2.,0.,0.,1.,.01,.2],
                               [0.,0.,2.5,0.,0.,1.,.01,.6],
                               [0.,0.,1.,0.,0.,1.,.01,.6],
                               [0.,0.,2.,0.,0.,1.,.01,.6]])
        self.owner = np.array([384,384,385,386,0,768],dtype="i4")

    def call(self,workers=1,groups=1):
        return self.lib.raster(self.field,self.owner,self.P,self.K,self.depth,self.ids,self.views,groups,workers,1.)

    def test_grouped_old_and_new_and_hidden(self):
        from splatgain.v3au_rays import packet
        a = self.call()
        b = self.call(workers=3)
        for x,y in zip(a,b,strict=True):
            np.testing.assert_array_equal(x,y)
        ray,tile,tau,seen = a
        self.assertEqual(seen,4)
        self.assertEqual(tile.tolist(),[192,384])
        self.assertEqual(ray.tolist(),[0,0])
        source = dict(tau=torch.from_numpy(tau), weight=torch.ones(1), ray=torch.from_numpy(ray),
                      tile=torch.from_numpy(tile), groups=1,blocks=576)
        result = packet(source,"cpu",dtype=torch.float64).survival.numpy()
        for k,(old,new) in enumerate(product([1.,.55,.1],[0.,.2,.8])):
            pre = (1.-.5*old)*(1.-.4*old)
            np.testing.assert_allclose(result[0,:,k],[pre,pre*(1.-new)],rtol=1.e-7)
            np.testing.assert_allclose(result[1,:,k],[1.,1.-.6*old],rtol=1.e-7)
        self.assertEqual(self.call(groups=2)[0].tolist(),[0,1])

    def test_projected_ellipse_against_matrix(self):
        rng = np.random.default_rng(802)
        for _ in range(64):
            x,y = rng.uniform(-.009,.009,2)
            n = rng.normal(size=3)
            n /= np.linalg.norm(n)
            self.field[0,:6] = [x,y,1.,*n]
            J = np.array([[120.,0.,-120.*x],[0.,120.,-120.*y]])
            A = J@((np.eye(3)-.96*np.outer(n,n))*.01**2)@J.T+np.eye(2)*(.09/16.)
            p = 120.*np.array([x,y])
            a = .5*np.exp(-.5*p@np.linalg.solve(A,p))
            ref = -np.log(.6)-np.log1p(-(a if a>=1./255 else 0.))
            self.assertAlmostEqual(self.call()[2][0,0,0,0],ref,places=5)

    def test_self_exclusion_and_bad_inputs(self):
        self.views[0,0] = 0
        with self.assertRaises(ValueError):
            self.call()
        self.views[0,0] = 1
        self.owner[0] = -1
        with self.assertRaises(ValueError):
            self.call()
        self.owner[0] = 384
        self.ids[0,8075] = 4
        with self.assertRaises(ValueError):
            self.call()
