"""Direct Schur complement, clock checks and finite differences of real image equations."""
import unittest
import numpy as np
import torch

from splatgain.v9_motion import exposure,profile,scatter,update,grid,equations,warp,solve


class MotionTest(unittest.TestCase):
    def test_full_system(self):
        torch.manual_seed(27)
        B,P,K,C,N=3,7,3,2,6
        shape=B,P,K,C
        J=torch.randn(*shape,6,dtype=torch.double)
        b,r=(torch.randn(*shape,dtype=torch.double)for _ in range(2))
        w=torch.rand(*shape,dtype=torch.double)
        src=torch.tensor([0,1,2])
        dest=torch.tensor([[2,1,5],[2,0,3],[0,4,1]])
        H,g=profile(J,b,r,w)
        self.assertGreater(H[:,0,7].abs().max(),.01)
        L,q=scatter(H,g,src,dest,N)
        eye=torch.eye(6*N+P*B,dtype=J.dtype)
        A=J.new_zeros(B,P,K,C,len(eye))
        for a in range(B):
            for i in range(P):
                for j in range(K):
                    x,y=6*src[a],6*dest[a,j]
                    A[a,i,j,:,x:x+6]=J[a,i,j]
                    A[a,i,j,:,y:y+6]=-J[a,i,j]
                    A[a,i,j,:,6*N+P*a+i]=b[a,i,j]
        A=A.flatten(0,3)
        G=(A.T*w.flatten())@A
        u=A.T@(w*r).flatten()
        raw=torch.linalg.solve(G+eye,-u)
        reduced=torch.linalg.solve(L+eye[:6*N,:6*N],-q)
        torch.testing.assert_close(reduced,raw[:6*N],atol=1.e-12,rtol=1.e-12)
        R,z=scatter(*profile(J,b,r,w,eliminate=False),src,dest,N)
        torch.testing.assert_close(R,G[:6*N,:6*N])
        torch.testing.assert_close(z,u[:6*N])
        torch.testing.assert_close(L.reshape(N,6,N,6).sum(2),L.new_zeros(N,6,6),atol=1.e-12,rtol=0.)

    def test_brackets(self):
        t=np.tile(np.eye(4),(4,1,1))
        t[:,0,3]=np.arange(4)*.1
        clock=np.arange(4)*.1
        d=clock+[.01,-.013,.006,.010]
        for a in (1.,0.,-1.):
            m=exposure(clock,d,t,np.arange(4),a)
            np.testing.assert_allclose(m[:,0,3],(d-clock)*a,atol=1.e-12)
        with self.assertRaises(ValueError):
            exposure(clock,clock+.08,t,np.arange(4))

    def test_linearisation(self):
        t=torch.eye(4,dtype=torch.double)[None].repeat(3,1,1)
        z=t.new_full((3,20,24),1.7)
        A=t.clone()
        A[:,0,3]=t.new_tensor([.009,.006,-.012])
        A[:,1,3]=t.new_tensor([-.008,.003,.002])
        t[:,0,3]=t.new_tensor([0,.021,-.023])
        t[:,1,3]=t.new_tensor([0,.034,-.031])
        k=(30.,32.,11.,10.)
        samples=grid(z,k,4,6)
        src=torch.tensor([0])
        dest=torch.tensor([[1,2]])
        torch.manual_seed(39)
        gray=torch.rand(z.shape,dtype=z.dtype)
        def terms(x,d):
            return equations(x,A,d,gray,k,src,dest,samples)
        J,b,r,w=terms(t,z)
        mask=w>0
        self.assertGreater(mask.sum(),60)
        eps=1.e-5
        for cam in (0,1):
            for j in range(6):
                step=t.new_zeros((3,6))
                step[cam,j]=eps
                diff=(terms(update(t,step),z)[2]-terms(update(t,-step),z)[2])/(2*eps)
                ref=J[...,j].clone()
                if cam:
                    ref[:,:,0]*=-1.
                    ref[:,:,1]=0.
                torch.testing.assert_close(diff[mask],ref[mask],atol=1.e-7,rtol=1.e-6)
        dz=torch.zeros_like(z)
        dz[0]=eps*(.012+.0025*z[0].square())
        diff=(terms(t,z+dz)[2]-terms(t,z-dz)[2])/(2*eps)
        torch.testing.assert_close(diff[mask],b[mask],atol=1.e-7,rtol=1.e-6)

    def test_zero_residual(self):
        t=torch.eye(4)[None].repeat(9,1,1)
        z=t.new_full((9,20,24),1.7)
        k=(30.,32.,11.,10.)
        c=torch.randint(0,256,(1,20,24,3)).byte().repeat(9,1,1,1)
        q=warp(c,z,t,k)
        self.assertTrue(torch.equal(q,c))
        fit,log=solve(t,t,z,c,k,steps=2,batch=4)
        torch.testing.assert_close(fit,t,rtol=0.,atol=1.e-6)
        self.assertTrue(all(v["weighted_error"]<1.e-10 for v in log))
        self.assertTrue(all(v["geo"]>0 for v in log))


if __name__=="__main__":
    unittest.main()
