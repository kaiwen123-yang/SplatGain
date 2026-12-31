import unittest
import torch
from splatgain.v8_owned_solve import solve,derive,given_switch,choose,energy


class JointResolution(unittest.TestCase):
    def cases(self,n=12):
        gen=torch.Generator().manual_seed(832)
        def rand(*args):
            return torch.rand(2,n,*args,dtype=torch.double,generator=gen)
        return (rand()*6.-3.,rand(6)*2.-1.,.1+rand(),.1+3*rand(),.2+2*rand(),rand(),
                .5+rand()[:,:6],.1*rand(),.7+.3*rand())

    def test_one_camera_block_matches_full_system(self):
        r,j,w,lam,_,u,d,_,_=self.cases()
        x,y,_,_,_=given_switch(r,j,w,lam,d,u)
        a=torch.cat((j,torch.eye(len(r[0]),dtype=j.dtype).expand(len(r),-1,-1)),2)
        v=w*(1.-u).square()
        h=(a.transpose(1,2)*v[:,None,:])@a+torch.diag_embed(torch.cat((d,lam),1))
        rhs=a.transpose(1,2)@(v*r)[...,None]
        ref=torch.linalg.solve(h,rhs).squeeze(-1)
        torch.testing.assert_close(torch.cat((x,y),1),ref)

    def test_target_derivative_includes_pose_response(self):
        r,j,w,lam,_,u,d,_,_=self.cases()
        *_,m=derive(j,r,w,lam,d,u)
        for i in range(u.shape[1]):
            h=torch.zeros_like(u)
            h[:,i]=1.e-5
            def response(v):
                return given_switch(r,j,w,lam,d,v)[2]
            value=(response(u+h)-response(u-h))/(2.e-5)
            torch.testing.assert_close(value,m[:,:,i],rtol=1.e-6,atol=1.e-8)
        self.assertGreater((m-m.transpose(-1,-2)).abs().max().item(),.001)

    def test_wholly_new_surface_is_not_an_anchor(self):
        r,j,w,lam,_,u,d,_,_=self.cases()
        u.fill_(1.)
        x,y,t,gamma,_=given_switch(r,j,w,lam,d,u)
        self.assertEqual((x.abs().sum()+y.abs().sum()+gamma.abs().sum()).item(),0.)
        torch.testing.assert_close(t,r)

    def test_both_block_updates_decrease_the_energy(self):
        args=self.cases()
        r,j,w,lam,mu,p,d,l,h=args
        u=p.clamp(min=l,max=h)
        x,y,t,_,_=given_switch(r,j,w,lam,d,u)
        v=choose(t,y,w,mu,p,l,h)
        start=energy(r,j,x,y,u,w,lam,mu,p,d)
        middle=energy(r,j,x,y,v,w,lam,mu,p,d)
        self.assertTrue((middle<=start+1.e-10).all())
        last=middle
        for n in (1,2,3,8,16):
            actual=solve(*args,steps=n)
            self.assertTrue((actual.energy<=last+1.e-10).all())
            last=actual.energy

    def test_unrolled_gradcheck(self):
        args=[x.requires_grad_()for x in self.cases(7)]
        def run(*v):
            q=solve(*v)
            return torch.cat([q.twist,q.old,q.new,q.cross.flatten(1)],1)
        self.assertTrue(torch.autograd.gradcheck(run,tuple(args),fast_mode=True))


if __name__=="__main__":
    unittest.main()
