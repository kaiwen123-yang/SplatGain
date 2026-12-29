"""Independent dense factor construction, deletion, and derivative checks."""
import unittest
import torch
from splatgain.v7_cavity import solve


def system():
    rng=torch.Generator().manual_seed(2714)
    def random(*n):
        return torch.randn(*n,generator=rng,dtype=torch.float64)
    cameras,sites,keys,near=3,5,5,3
    a=torch.tensor([[0,1,2,1,4],[1,1,4,3,0],[3,2,4,4,0]])
    mask=torch.ones_like(a,dtype=torch.bool)
    mask[0,0]=False
    mask[2,3]=False
    J=random(cameras,sites,near,6)
    L=random(cameras,sites,6)
    L[...,:3]=torch.nn.functional.normalize(L[...,:3],dim=-1)
    q=random(cameras,sites,near)
    r=random(cameras,sites)
    b=dict(J=J,A=random(*q.shape),B=random(*q.shape),obs=q,before=random(*q.shape),L=L,
             id=a,g=random(keys,14),match=mask,resid=r)
    w=[random(*q.shape).abs(),random(*q.shape).abs()*mask[...,None],random(*r.shape).abs()*mask,
       .2+random(*r.shape).abs(),.2+random(*r.shape).abs()]
    prior=random(cameras,6),random(cameras,6).abs()+2.
    return b,w,prior


def direct(b,w,p,drop=None):
    n,N=b["id"].shape
    m=len(b["g"])
    measures=b["J"].shape[-2]
    num=6*(n-1)+3*m+n*N
    X=torch.eye(num,dtype=b["g"].dtype)
    C=torch.cat([X.new_zeros(1,6,num),X[:6*(n-1)].reshape(n-1,6,num)])
    D=X[6*(n-1):6*(n-1)+3*m].reshape(m,3,num)
    V=X[-n*N:].reshape(n,N,num)
    terms=[]
    def add(row,scale,truth=0.):
        terms.append((row,scale,truth))
    for i in range(1,n):
        for t in range(6):
            add(C[i,t],6.)
            add(C[i,t],p[1][i,t],p[0][i,t])
    for a in range(m):
        for t in range(3):
            add(D[a,t],.35)
    for i in range(n):
        for j in range(N):
            v=V[i,j]
            if (i,j)==drop:
                add(v,1.)
                continue
            u=b["L"][i,j,:3]@D[b["id"][i,j]]*b["match"][i,j]
            for t in range(measures):
                add(b["J"][i,j,t]@C[i]+b["A"][i,j,t]*v,w[0][i,j,t],b["obs"][i,j,t])
                add(b["B"][i,j,t]*u,w[1][i,j,t],b["before"][i,j,t])
            add(b["L"][i,j]@C[i]-u+v,w[2][i,j],b["resid"][i,j])
            add(u,w[3][i,j])
            add(v,w[4][i,j])
    value=lambda t:torch.as_tensor(t,dtype=X.dtype)
    A=torch.stack([row for row,_,_ in terms])
    weight=torch.stack([value(t) for _,t,_ in terms])
    target=torch.stack([value(t) for _,_,t in terms])
    H=(A.T*weight)@A
    grad=(A.T*weight)@target
    z=torch.linalg.solve(H,grad)
    return z,C,D,V,torch.linalg.inv(H)


class Cavity(unittest.TestCase):
    def test_reference_and_tiling(self):
        b,w,p=system()
        z,C,D,V,H=direct(b,w,p)
        r=solve(b,w,p,leave=True)
        for k,desired in (("x",C@z),("delta",D@z),("v",V@z)):
            torch.testing.assert_close(r[k],desired,atol=1.e-10,rtol=1.e-10)
        small=solve(b,w,p,leave=True,chunk_elements=100)
        for k in ("x","u","v","delta","other","old","variance"):
            torch.testing.assert_close(small[k],r[k],atol=1.e-10,rtol=1.e-10)
        self.assertTrue((solve(b,w,p,fixed=True)["x"]==0).all())

    def test_local_cavity_matches_separate_full_refit(self):
        b,w,p=system()
        pred=solve(b,w,p,leave=True)
        for i in range(3):
            for j in range(5):
                z,C,D,V,H=direct(b,w,p,(i,j))
                u=b["L"][i,j,:3]@D[b["id"][i,j]]*b["match"][i,j]
                R=torch.cat([C[i],u[None]])
                torch.testing.assert_close(pred["other"][i,j],C[i]@z,atol=1.e-10,rtol=1.e-10)
                torch.testing.assert_close(pred["old"][i,j],u@z,atol=1.e-10,rtol=1.e-10)
                torch.testing.assert_close(pred["variance"][i,j],R@H@R.T,atol=1.e-10,rtol=1.e-10)

    def test_derivatives_and_old_observations_change_camera(self):
        b,w,p=system()
        for x in w:
            x.requires_grad_()
        z,C,D,V,H=direct(b,w,p)
        out=solve(b,w,p)
        expected=(C@z).square().sum()+(D@z).square().sum()+(V@z).square().sum()
        got=sum(out[k].square().sum()for k in ("x","delta","v"))
        a=torch.autograd.grad(expected,w)
        y=torch.autograd.grad(got,w)
        for i,j in zip(a,y):
            torch.testing.assert_close(i,j,atol=1.e-9,rtol=1.e-9)
        r=solve(b,w,p,leave=True)
        du,dg=torch.autograd.grad(r["x"].square().sum(),(w[1],w[2]),retain_graph=True)
        self.assertGreater(float(du.norm()),1.e-6)
        self.assertGreater(float(dg.norm()),1.e-6)
        dz=torch.autograd.grad(r["old"].square().sum()+r["other"].square().sum(),w)
        self.assertTrue(all(torch.isfinite(v).all()for v in dz))

    def test_one_ray_cannot_validate_its_own_change(self):
        b,w,p=system()
        u=solve(b,w,p,leave=True)
        b["resid"][1,1]+=7.
        b["obs"][1,1]+=4.
        b["before"][1,1]-=5.
        v=solve(b,w,p,leave=True)
        self.assertGreater(float((v["x"]-u["x"]).abs().max()),.001)
        for k in ("other","old"):
            torch.testing.assert_close(u[k][1,1],v[k][1,1],atol=1.e-10,rtol=1.e-10)


if __name__=="__main__":
    unittest.main()
