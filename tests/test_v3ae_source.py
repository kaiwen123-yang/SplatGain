import os
import unittest
import numpy as np
try:
    import torch
    from scipy.spatial.transform import Rotation
    from splatgain.v3ae_factors import SLOTS,STEP,Factors,accumulate,assemble,parameterize,objective,solve
except ImportError:
    torch = None

NATIVE = os.getenv("SG_FACTORS_LIB")


def fixture():
    g = np.array([[-.005,.006,1.600, .6,0.,.8, .024,.50, .81,.20,.67],
                  [.007,.004,1.654, 0.,.8,.6, .019,.20, .38,.11,.59],
                  [.005,.007,1.800, .0,0.,1., .030,.45, .72,.38,.30],
                  [.014,.001,2.025, .6,.8,.0, .025,.20, .43,.87,.57]])
    # Avoid grazing incidence at the last sample.
    g[-1,3:6] = [.48,.36,.8]
    owner = np.array([4,1+SLOTS,2*SLOTS+2,9],"i4")
    K = np.array([[131.25,0.,79.625],[0.,131.25,59.625],[0.,0.,1.]])
    T = np.tile(np.eye(4),(3,1,1))
    T[1,:3,3] = [.015,.01,.02]
    T[2,:3,3] = [-.002,.003,-.004]
    T[2,:3,:3] = Rotation.from_rotvec([.001,.0005,-.0008]).as_matrix()
    rgb = np.zeros((3,120,160,3),"f")
    depth = np.zeros((3,120,160),"f")
    rgb[2,60,80] = [.17,.42,.53]
    depth[2,60,80] = 1.74
    return g,owner,T,K,rgb,depth


def single(g,T,K,z):
    R = T[:3,:3]
    p = (g[:,:3]-T[:3,3])@R
    n = g[:,3:6]@R
    A = np.eye(3)-.96*n[:,:,None]*n[:,None,:]
    J = np.repeat(K[None,:2,:],len(g),axis=0)
    J[:,:,2] = -p[:,:2]/p[:,2:]*K.diagonal()[:2]
    J /= p[:,2:,None]
    cov = (J@A@J.transpose(0,2,1))*g[:,6,None,None]**2+np.eye(2)*(.09/16)
    e = p[:,:2]/p[:,2:]*K.diagonal()[:2]+K[:2,2]-np.array([80.,60.])
    power = np.einsum("ni,nij,nj->n",e,np.linalg.inv(cov),e)
    a = np.exp(-.5*power)*g[:,7]
    assert (a>1./255.).all() and (np.diff(p[:,2])>0.).all()
    t = np.cumprod(np.r_[1.,1.-a])
    w = a*t[:-1]
    return np.r_[w@g[:,8:]+t[-1]*.05,w@(p[:,2]-z),t[-1]],w


def transport(g,i,v):
    q = g.copy()
    x = v[:6]*np.array(STEP)
    R = Rotation.from_rotvec(x[3:]).as_matrix()
    q[i,:3] = R@q[i,:3]+x[:3]
    q[i,3:6] = R@q[i,3:6]
    q[i,7] *= 1.+v[6]*(-1. if i in (0,2) else 4.)
    return q


def brute():
    g,owner,T,K,rgb,depth = fixture()
    z = float(depth[2,60,80])
    Y,w = single(g,T[2],K,z)
    err = Y-np.r_[rgb[2,60,80],0.,0.]
    color = 1./(.15**2+.25*err[:3].dot(err[:3]))
    W = np.diag([color]*3+[1./((.025+.008*z*z)**2+.25*err[3]**2),4.])
    block = np.zeros((3,3,27))
    act = np.zeros((3,3,SLOTS,8))
    for i,index in enumerate(owner):
        s,m = divmod(index,SLOTS)
        J = []
        eps = 1.e-5
        for u in np.eye(7):
            a = single(transport(g,i,eps*u),T[2],K,z)[0]
            b = single(transport(g,i,-eps*u),T[2],K,z)[0]
            J.append((a-b)/(2*eps))
        J = np.array(J).T
        if s==2:
            J[:,:6] = 0.
        U = (J.T@W@J)*(w.sum()/w[i])
        f = -J.T@W@err
        block[2,s,:21] += U[:6,:6][np.tril_indices(6)]
        block[2,s,21:] += f[:6]
        act[2,s,m] += np.r_[U[6,6],f[6],U[6,:6]]
    return block,act,Y


@unittest.skipUnless(torch is not None,"PyTorch and SciPy required")
class SourceGraph(unittest.TestCase):
    @unittest.skipUnless(NATIVE,"set SG_FACTORS_LIB to the CUDA library")
    def test_physical_jacobian_and_all_quadratic_terms(self):
        p,d,v = accumulate(NATIVE,*fixture())
        ph,dh,y = brute()
        np.testing.assert_allclose(v[2,60,80],y,rtol=2.e-5,atol=2.e-6)
        np.testing.assert_allclose(p,ph,rtol=4.e-4,atol=5.e-4)
        np.testing.assert_allclose(d,dh,rtol=4.e-4,atol=5.e-4)
        self.assertEqual(np.count_nonzero(p[2,2]),0)
        self.assertEqual(np.count_nonzero(d[2,2,:,2:]),0)

    def test_common_motion_and_gauge(self):
        p,d,_ = brute()
        a = assemble(torch.from_numpy(p),torch.from_numpy(d))
        common = torch.arange(6,dtype=torch.double).repeat(3)
        self.assertLess((a.H@common).abs().max(),1.e-10)
        self.assertLess(a.f.dot(common).abs(),1.e-10)
        self.assertLess((a.U@common).abs().max(),1.e-10)
        self.assertLess((a.H-a.H.T).abs().max(),1.e-10)
        p,ids,T,K,rgb,z = fixture()
        rot = Rotation.from_rotvec([.2,-.03,.15]).as_matrix()
        tr = np.array([.1,.48,-.3])
        q = p.copy()
        q[:,:3] = p[:,:3]@rot.T+tr
        q[:,3:6] = p[:,3:6]@rot.T
        A = T[2].copy()
        A[:3,:3] = rot@A[:3,:3]
        A[:3,3] = rot@A[:3,3]+tr
        np.testing.assert_allclose(single(q,A,K,1.74)[0],single(p,T[2],K,1.74)[0],atol=1.e-12)

    def test_direct_active_reference_and_gradient(self):
        from scipy.optimize import minimize
        a,b,_ = brute()
        p = assemble(torch.from_numpy(a),torch.from_numpy(b))
        weights = torch.zeros(3,192,6,dtype=torch.double,requires_grad=True)
        h = parameterize(p,weights)
        x,u,_,history = solve(h,rounds=240,audit=True)
        self.assertTrue((torch.diff(torch.stack(history)).detach()<=1.e-10).all())
        self.assertEqual(x[:6].abs().max(),0.)
        v = p.D.nonzero().flatten()
        A = torch.cat((torch.cat((h.H[6:,6:],h.U[v,6:].T),1),
                       torch.cat((h.U[v,6:],h.D[v].diag()),1)),0).detach().numpy()
        f = torch.cat((h.f[6:],h.d[v])).detach().numpy()
        self.assertGreater(np.linalg.eigvalsh(A).min(),0.)
        bounds = [(None,None)]*12+[(-.25,.75) if k%2 else (0.,1.) for k in v.tolist()]
        result = minimize(lambda q:.5*q@A@q-q@f,np.zeros(len(f)),jac=lambda q:A@q-f,
                          method="L-BFGS-B",bounds=bounds,options={"ftol":1.e-15,"gtol":1.e-10,"maxiter":4000})
        self.assertTrue(result.success)
        obtained = torch.cat((x[6:],u[v])).detach().numpy()
        self.assertLess(abs(.5*obtained@A@obtained-obtained@f-result.fun),1.e-8)
        goal = (x*x).sum()+u[v].square().sum()
        goal.backward()
        self.assertTrue(torch.isfinite(weights.grad).all())
        self.assertGreater(weights.grad.norm(),1.e-9)

    def test_weighted_majorization(self):
        rng = np.random.default_rng(178)
        for _ in range(250):
            n = int(rng.integers(1,80))
            q = rng.normal(size=(n,5))
            w = rng.random(n)
            w /= w.sum()
            precision = rng.random(5)
            r = rng.normal(size=5)
            a = ((r+q.sum(0))**2)@precision
            b = w@((r+q/w[:,None])**2)@precision
            self.assertLessEqual(a,b+1.e-8)
