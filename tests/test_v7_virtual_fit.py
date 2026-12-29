"""CUDA gradient and exact captured optical tape on multiple views."""
import unittest
import torch
from splatgain.v7_virtual_fit import capture,differentiate,fit
from splatgain.v7_observe import render


def objective(tape,sizes,targets,weights,state):
    i,m,d=tape.unbind(-1)
    alpha=(state[i.long()]*m).clamp_max(.999)
    left=(1.-alpha).cumprod(-1)
    prev=torch.cat((torch.ones_like(left[:,:,:1]),left[:,:,:-1]),-1)
    a=1.-left[:,:,-1]
    z=(prev*d*alpha).sum(-1)/a.clamp_min(.08)
    e=(z-targets).abs()
    def huber(x,b):
        y=x.clamp_max(b)
        return y*(x-.5*y)
    value=huber((e-.055).relu(),.30)+.022*huber(e,.4)+.75*(.56-a).relu().square()
    front=(.115+z[:,1:2]-z[:,[0,2]]).relu()
    return weights.abs()*(value.sum(-1)+(weights>0)*.6*huber(front,.24).sum(-1))


@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class VirtualLoss(unittest.TestCase):
    def test_derivative(self):
        rng=torch.Generator().manual_seed(11)
        data=torch.rand(9,3,8,3,generator=rng).double()
        data[:,:,:,0]=(data[:,:,:,0]*31).floor()
        data[:,:,:,2]=data[:,:,:,2].sort(-1).values*3.+.5
        data[0,:,:,1]*=.002
        data[1,:,:,1]*=.07
        targets=torch.rand(9,3,generator=rng).double()+1.
        weights=torch.linspace(-.5,1.2,9,dtype=torch.float64)
        sizes=torch.full((9,3),8,dtype=torch.int32)
        state=torch.linspace(.34,.87,31,dtype=torch.float64,requires_grad=True)
        truth=objective(data,sizes,targets,weights,state)
        truth.sum().backward()
        dev=state.detach().float().cuda()
        g=torch.zeros_like(dev)
        loss=differentiate(data.float().cuda(),sizes.cuda(),targets.float().cuda(),weights.float().cuda(),dev,g)
        torch.testing.assert_close(loss.cpu().double(),truth,rtol=3.e-5,atol=3.e-6)
        torch.testing.assert_close(g.cpu().double(),state.grad,rtol=2.e-4,atol=4.e-6)
        delta=torch.randn(31,generator=rng,dtype=torch.float64)
        pos,neg=[objective(data,sizes,targets,weights,state+s*delta*1.e-6).sum()for s in (1,-1)]
        self.assertAlmostEqual(float((pos-neg).detach()/2.e-6),float(g.cpu().double()@delta),places=5)

    def test_capture(self):
        from experiments.v4_sources import preload
        preload()
        g=torch.tensor([[0.,0.,z,1.,0.,0.,0.,.072,.062,.013,a,.2,.7,.5]
             for z,a in ((1.4,.36),(1.8,.80),(2.,.42))],device="cuda")
        K=g.new_tensor([[60.,0.,10.5],[0.,60.,10.5],[0.,0.,1.]])
        V=torch.eye(4,device=g.device)[None].repeat(2,1,1)
        V[1,0,3]=.022
        img,opacity,meta=render(g,V,K,21,21)
        subset=torch.tensor([[219,220,221],[660,661,662]],device=g.device)
        tape,sizes=capture(g,meta,subset,5)
        ids,m,d=tape.unbind(-1)
        a=1.-(1.-m).prod(-1)
        z=(m*torch.cat((torch.ones_like(m[:,:,:1]),(1.-m).cumprod(-1)[:,:,:-1]),-1)*d).sum(-1)/a
        torch.testing.assert_close(a,opacity.flatten()[subset],atol=2.e-6,rtol=1.e-5)
        torch.testing.assert_close(z,img[...,3].flatten()[subset],atol=2.e-6,rtol=1.e-5)
        self.assertTrue((sizes<=3).all()and (ids.max()==2))
        _,truncated=capture(g,meta,subset,1)
        self.assertTrue((truncated>1).any()and torch.equal(truncated,sizes))
        desired=z.clone()
        desired+=.15
        selection=tape,sizes,desired,-g.new_ones(len(subset))
        result=list(fit(g,selection,steps=(1,24),allow=g.new_tensor([True,False,True]).bool()))
        self.assertLess(result[-1][2],result[0][2])
        self.assertEqual(float(result[-1][1][1,10]),float(g[1,10]))
        self.assertTrue((result[-1][1][:,10]<=g[:,10]).all())


if __name__=="__main__":
    unittest.main()
