import unittest
import torch
from splatgain.v3z_schur import normals,system,curvature,objective,solve,choice


class TestProfile(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(281)
        self.x = torch.randn(2,7,28,9,dtype=torch.double)
        self.G = normals(self.x[...,:6],self.x[...,6:8],self.x[...,8])
        self.p = system(self.G)

    def test_equal_after_eliminating_camera(self):
        p = self.p
        for b in range(2):
            L = torch.block_diag(*p["L"][b].unbind(0))
            U = p["U"][b]
            matrix = torch.cat([torch.cat([p["H"][b],U.T],1),torch.cat([U,L],1)],0)
            force = torch.cat((p["f"][b],p["d"][b].flatten()))
            full = torch.linalg.solve(matrix,force)
            Q = L-U@torch.linalg.solve(p["H"][b],U.T)
            action = torch.linalg.solve(Q,p["s"][b].flatten())
            torch.testing.assert_close(full[6:],action)
            torch.testing.assert_close(p["free"][b]-p["effect"][b]@action,full[:6])
            self.assertGreater(float(torch.linalg.eigvalsh(Q).min()),0.)
            self.assertGreaterEqual(float(torch.linalg.eigvalsh(torch.diag(p["major"][b].flatten())-Q).min()),-1.e-9)
            torch.testing.assert_close(p["diag"][b].flatten(),Q.diagonal())

    def test_projected_descent_and_budget(self):
        last = torch.zeros(2,dtype=self.G.dtype)
        for n in range(10):
            camera,a = solve(self.p,cap=3,iterations=n)
            cost = objective(self.p,a)
            self.assertTrue((cost<=last+1.e-10).all())
            self.assertTrue((a.gt(0).sum(1)<=3).all() and a.max()<=1.)
            last = cost
            rhs = self.p["f"]-(self.p["U"].transpose(1,2)@a.flatten(1)[...,None])[...,0]
            torch.testing.assert_close((self.p["H"]@camera[...,None])[...,0],rhs)
        self.assertLess(float(last.max()),0.)

    def test_cross_has_both_signs(self):
        x = torch.zeros(1,3,2,9,dtype=torch.double)
        x[...,0] = 1.
        x[0,:2,:,6] = 2.
        x[0,2,:,6] = -2.
        x[...,8] = 4.
        p = system(x.transpose(2,3)@x)
        a = torch.zeros(1,3,2,dtype=torch.double)
        a[0,0,0] = 1.
        q = curvature(p,a)
        self.assertLess(float(q[0,1,0]),0.)
        self.assertGreater(float(q[0,2,0]),0.)
        self.assertEqual(int(curvature(system(x.transpose(2,3)@x,coupled=False),a)[0,1:,0].count_nonzero()),0)

    def test_no_observation_keeps_origin(self):
        p = system(torch.zeros_like(self.G))
        x,a = solve(p,cap=5)
        self.assertEqual(int(a.count_nonzero()+x.count_nonzero()),0)
        with self.assertRaises(ValueError):
            choice(p,8)

    def test_coefficients_differentiable(self):
        z = torch.randn(1,2,6,dtype=torch.double,requires_grad=True)
        def f(c):
            p = system(self.G[:1,:2],c)
            return torch.cat([p["s"].flatten(),p["diag"].flatten(),p["free"].flatten()])
        self.assertTrue(torch.autograd.gradcheck(f,(z,)))
