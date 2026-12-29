import unittest
import torch
from splatgain.v7_aperture import registration,tiles
from splatgain.v7_aperture_solve import joint


class Elimination(unittest.TestCase):
    def test_full_and_deletion(self):
        rng=torch.Generator().manual_seed(29)
        def rand(*shape):
            return torch.randn(shape,generator=rng,dtype=torch.float64)
        n,p,r,c,o=2,3,5,6,4
        A,B,f,y=(rand(n,p,r,2,k)for k in (c,o,1,1))
        f=f[...,0]
        y=y[...,0]
        prior=rand(n,c)
        dc,do,du=[v.abs()+.2 for v in (rand(n,c),rand(n,p,o),rand(n,p,r))]
        answer=joint(A,B,f,y,prior,dc,do,du)
        for b in range(n):
            N=c+p*o+p*r
            D=A.new_zeros(p,r,2,N)
            D[...,:c]=A[b]
            for i in range(p):
                D[i,:,:,c+i*o:c+(i+1)*o]=B[b,i]
                for k in range(r):
                    D[i,k,:,c+p*o+i*r+k]=f[b,i,k]
            design=D.flatten(0,2)
            H=torch.diag(torch.cat([dc[b],do[b].flatten(),du[b].flatten()]))
            w=A.new_zeros(N)
            w[:c]=prior[b]
            def solve(included):
                X=design[included]
                return torch.linalg.solve(H+X.T@X,H@w+X.T@y[b].flatten()[included])
            full=solve(slice(None))
            got=torch.cat([answer["pose"][b],answer["old"][b].ravel(),answer["birth"][b].ravel()])
            torch.testing.assert_close(got,full,rtol=1.e-9,atol=1.e-9)
            for i in range(p):
                for j in range(r):
                    x=solve(torch.arange(len(design))//2!=i*r+j)
                    a=A[b,i,j]@x[:c]
                    m=B[b,i,j]@x[c+i*o:c+(i+1)*o]
                    for k,v in (("other_camera",a),("other_old",m),("unseen",y[b,i,j]-a-m)):
                        torch.testing.assert_close(v,answer[k][b,i,j],atol=1.e-9,rtol=1.e-9)

    def test_backprop(self):
        torch.manual_seed(702)
        u=torch.randn(1,2,3,2,2,dtype=torch.float64,requires_grad=True)
        w=torch.randn(1,2,3,2,dtype=u.dtype)
        constant=u.detach().clone()+.1
        def check(v):
            reply=joint(v,constant,w,2.*w,w[:,0,0],w[:,0,0].abs()+.2,
                w[:,:,1].abs()+1.,w[...,0].abs()+1.)
            return reply["pose"].sum()+reply["other_old"].square().sum()
        self.assertTrue(torch.autograd.gradcheck(check,(u,),eps=1.e-6,atol=1.e-5))

    def test_windows(self):
        p=torch.zeros(2,48,64,16)
        p[...,2]=1.
        p[:,8:16,16:24,5]=1.4
        ids=tiles(p,24)
        self.assertEqual(ids.shape,(2,24,64))
        for i in range(2):
            self.assertEqual(ids[i].unique().numel(),24*64)
            self.assertEqual(int(ids[i,0,0]),8*64+16)
        img=p[...,:4].clone()
        img[...,3]=1.4
        v=registration(img,p[...,0],ids,[80.,80.,32.,24.])
        self.assertTrue((v[...,1,:]==0.).all())
        self.assertTrue((v[...,0,2]==-.01).all())


@unittest.skipUnless(torch.cuda.is_available(),"D57 CUDA required")
class Footprint(unittest.TestCase):
    def test_depth_columns(self):
        from splatgain.v7_aperture import optics
        from splatgain.v7_observe import render
        from experiments.v4_sources import preload
        preload()
        torch.set_num_threads(1)
        g=torch.tensor([[0.,0.,1.3+.1*i,1.,0.,0.,0.,.08,.08,.026,.25-.02*i,.7,.2,.4]
                        for i in range(8)],device="cuda")
        K=g.new_tensor([[60.,0.,10.5],[0.,60.,10.5],[0.,0.,1.]])
        V=torch.eye(4,device=g.device)[None]
        ids=torch.tensor([[[219,220,221]]],device=g.device)
        view,alpha,meta=render(g,V,K,21,21)
        target=g.new_tensor([.7,2.6]).expand(*ids.shape,2)
        old,add,keep=optics(g,meta,ids,target,21,21)
        self.assertTrue(keep.all())
        def sample(q):
            x,y,_=render(q,V,K,21,21)
            return torch.stack([x[...,3].flatten()[ids],y.flatten()[ids]],-1)
        eps=.002
        observed=(sample(g)-sample(g*g.new_tensor([1.]*10+[1.-eps]+[1.]*3)))/eps
        torch.testing.assert_close(observed,old.sum(-1),atol=.0004,rtol=.006)
        for j,z in enumerate((.7,2.6)):
            q=g[:1].clone()
            q[:,2]=z
            q[:,10]=.006
            diff=(sample(torch.cat([g,q]))-sample(g))/.006
            torch.testing.assert_close(diff[0,0,1],add[0,0,1,:,j],atol=.002,rtol=.008)


if __name__=="__main__":
    unittest.main()
