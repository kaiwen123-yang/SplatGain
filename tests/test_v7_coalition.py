"""Compare optical attribution with explicitly materialized mixed maps."""
import unittest
import torch
from splatgain.v7_coalition import shares,policy


@unittest.skipUnless(torch.cuda.is_available(),"CUDA")
class Shares(unittest.TestCase):
    def test_pair_telescope(self):
        for N in (2,7,15):
            B,H,W=2,2,3
            gen=torch.Generator(device="cuda").manual_seed(N*13)
            def rand(*shape):
                return torch.rand(*shape,device="cuda",generator=gen)
            uv=rand(B,N,2)*1.2+.6
            co=rand(B,N,3)*.1+uv.new_tensor([.60,-.04,.84])
            Z=torch.linspace(.6,.95,N,device="cuda")[None].expand(B,-1)
            truth=rand(B,H,W)*.4+.5
            meta=dict(means2d=uv,conics=co,depths=Z,tile_size=16,
                       flatten_ids=torch.arange(B*N,device="cuda",dtype=torch.int32),
                       isect_offsets=torch.tensor([0,N],device="cuda",dtype=torch.int32))
            x=(rand(N)*200).byte()
            y=(rand(N)*200).byte()
            x[::2]=0
            y[1::2]=0
            yy,xx=torch.meshgrid(torch.arange(H,device="cuda"),torch.arange(W,device="cuda"),indexing="ij")
            du,dv=(uv[:,:,None,None]-torch.stack([xx+.5,yy+.5],-1)).unbind(-1)
            a,b,c=co[:,:,None,None].unbind(-1)
            kernel=torch.exp(-.5*(a*du.square()+c*dv.square())-b*du*dv)
            def value(op):
                alpha=(kernel*(op[None,:,None,None].float()/255.)).clamp_max(.999)
                alpha=alpha*(alpha>=1/255.)
                T=(1-alpha).cumprod(1)
                A=1.-T[:,-1]
                input=torch.cat([torch.ones_like(T[:,:1]),T[:,:-1]],1)
                z=(input*alpha*Z[:,:,None,None]).sum(1)/A.clamp_min(1.e-8)
                e=(z-truth).abs()
                weight=((A-.38)*4).clamp(0,1)
                result=weight*(((.14-e)/.08).clamp(0,1)+.27*((.045-e)/.035).clamp(0,1)+.18*torch.exp(-e/.075)+.54)
                return result-.14*weight*((truth-z-.06)/.08).clamp(0,1)
            data=uv.new_zeros(N,16)
            counts=torch.zeros(2,device="cuda",dtype=torch.int32)
            net=shares(meta,x,y,truth,data,counts)
            torch.testing.assert_close(net,value(y)-value(x),atol=1.e-5,rtol=3.e-5)
            for col,order in ((12,list(range(N))),(13,list(reversed(range(N))))):
                work=x.clone()
                for j in order:
                    before=value(work)
                    work[j]=y[j]
                    diff=value(work)-before
                    torch.testing.assert_close(data[j,col],diff.sum(),atol=3.e-5,rtol=2.e-5)
            torch.testing.assert_close(data[:,0]-data[:,1],.5*(data[:,12]+data[:,13]),atol=3.e-6,rtol=3.e-5)
            if N==15:
                self.assertGreater(int(counts[1]),0)
            for label in ("net","forward","reverse","soft","risk","consensus","restore","shuffled"):
                fraction=policy(data,x,y,label)
                self.assertTrue(((fraction>=0)&(fraction<=256)).all())
            delta=y.int()-x.int()
            def hist(name):
                accepted=policy(data,x,y,name)>0
                return torch.bincount(delta[accepted].long()+255,minlength=511)
            self.assertTrue(torch.equal(hist("net"),hist("shuffled")))


if __name__=="__main__":
    unittest.main()
