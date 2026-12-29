import unittest
import torch
from splatgain.v7_subsets import descriptor,energies,neutral


def synthetic():
    g=torch.Generator().manual_seed(789)
    def uniform(*shape):
        return torch.rand(2,3,*shape,dtype=torch.float64,generator=g)
    def normal(*shape):
        return torch.randn(2,3,*shape,dtype=torch.float64,generator=g)
    data=dict(permit=None,J=normal(12,6),A=normal(12),B=normal(12),obs=normal(12),before=normal(12),
              match=uniform()>.2,L=normal(6),resid=normal())
    terms=uniform(12),uniform(12),uniform()*data["match"],uniform()+.25,uniform()+.4
    return data,terms,normal(6),normal(),uniform()


class Evidence(unittest.TestCase):
    def test_dense_gaussian_marginal(self):
        data,terms,x,u0,var=synthetic()
        energy,old,new,link=energies(data,terms,x,u0,var)
        for i in range(2):
            for j in range(3):
                b={k:a[i,j]for k,a in data.items()if a is not None}
                w,q,p,h,l=[a[i,j]for a in terms]
                for mask in range(8):
                    sk=x[i,j] if mask&1 else torch.zeros_like(x[i,j])
                    prior=b["match"]/(.45+var[i,j])
                    target=prior*u0[i,j]/(h+prior)
                    d=b["resid"]-b["L"]@sk
                    p0=1.-.985*float(mask&4!=0)
                    r=torch.cat([b["obs"]-b["J"]@sk,b["before"],d.reshape(1)])
                    z=torch.zeros_like(b["A"])
                    J=torch.cat([torch.stack([z,b["A"]],1),torch.stack([b["B"],z],1),r.new_tensor([[-1.,1.]])])
                    active=[bool(mask&2),bool(mask&4)]
                    M=torch.diag(torch.cat([w,q,(p*p0).reshape(1)]))
                    precision=torch.diag(torch.stack([h+prior,l])[active])
                    offset=torch.stack([target,l*0])[active]
                    J=J[:,active]
                    P=J.T@M@J+precision
                    rhs=J.T@M@r+precision@offset
                    sol=torch.linalg.solve(P,rhs)
                    residual=r-J@sol
                    value=residual@M@residual+(sol-offset)@precision@(sol-offset)
                    value+=torch.linalg.slogdet(P).logabsdet-torch.linalg.slogdet(precision).logabsdet
                    expected=value-b["match"]*r.new_tensor(p0).log()
                    torch.testing.assert_close(expected,energy[i,j,mask])
                    vec=r.new_zeros(2)
                    vec[active]=sol
                    torch.testing.assert_close(vec,torch.stack([old[i,j,mask],new[i,j,mask]]))
                    torch.testing.assert_close(residual[-1],link[i,j,mask])

    def test_derivative_and_control(self):
        b,terms,x,u,v=synthetic()
        f=lambda p:energies(b,terms,p,u,v)[0]
        self.assertTrue(torch.autograd.gradcheck(f,(x.requires_grad_(True),),fast_mode=True))
        features=descriptor(b,terms,x,u,v)
        flags=neutral(x)
        self.assertEqual(features.shape,(2,3,8,15))
        torch.testing.assert_close(features[...,:3],flags[...,:3])
        self.assertTrue((flags[...,3:]==0.).all())
        self.assertTrue(features.isfinite().all())


if __name__=="__main__":
    unittest.main()
