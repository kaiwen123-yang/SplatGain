"""Learn the incremental camera/surface response of a protected, measured field."""
import torch
from torch import nn
from .v8_bound import solve,interval
from .v8_groups import WIDTH
from .v8_rendered import RenderedEditor
from .v8_schur import RaySolver,eliminate


KINDS=("joint","plain","outer","pool","quadratic","pool_native","odds")


class ConstrainedSolver(RaySolver):
    """Control the returned messages independently from the physical write."""
    def __init__(self,kind):
        if kind not in KINDS:
            raise ValueError("unknown protected editor")
        super().__init__({"pool_native":"pool","quadratic":"joint","odds":"joint"}.get(kind,kind),WIDTH)
        self.mode=kind
        self.sources=nn.Linear(12,768,bias=False)
        nn.init.zeros_(self.sources.weight)
        self.records=[]
        self.steps=5

    def relation(self,ans):
        return 2.*torch.tanh(20.*ans.odds)

    def forward(self,x,r,j,b,variant="live",return_state=False,graph=None):
        assert graph is None and x.shape[-1]==WIDTH+12
        extra=x[...,WIDTH:]
        lo,hi=interval(extra.reshape(*extra.shape[:-1],2,6))
        z=self.input(torch.cat((x[...,:WIDTH],r[...,None],j,b[...,None]),-1))+self.sources(extra)
        influence=None
        mid=len(self.blocks)//2
        for i,block in enumerate(self.blocks):
            z=block(z,self.kind,influence if variant!="nobias" else None)
            if (i+1)%mid:
                continue
            stage=(i+1)//mid-1
            logits=self.precision[stage](z).float()
            with torch.autocast(device_type=z.device.type,enabled=False):
                vals=logits.sigmoid()
                w=.03+2.*vals[...,0]
                lam=.08+6.*vals[...,1]
                mu=.12+4.*vals[...,2]
                prior=vals[...,3]
                damp=.15+15.*vals[...,4:].mean(1)
                if self.mode=="quadratic" or variant=="unbounded":
                    ans=eliminate(r,j,b,w,lam,mu,prior,damp,variant!="fixed")
                    direction=b.tanh()
                    influence=(ans.cross*direction[:,:,None]*direction[:,None,:]*8.).clamp(-4.,4.)
                    sixth=ans.leave_out
                    self.records.append(torch.stack([torch.zeros_like(r[:,0])]*4,1))
                else:
                    # A supported old surface can exert a larger camera force. All
                    # measurements still admit a nonzero interval of locally quadratic motion.
                    cap=w*(.65+1.3*extra[...,0]+.4*extra[...,6])
                    if variant=="open":
                        lo,hi=torch.zeros_like(lo),torch.ones_like(hi)
                    ans=solve(r,j,b,w,lam,mu,prior,damp,lo,hi,cap,
                              steps=self.steps,movable=variant!="fixed")
                    influence=2.*torch.tanh(5.*ans.cross)
                    if self.mode=="odds":
                        influence=self.relation(ans)
                    if variant=="transpose":
                        influence=influence.transpose(-1,-2).contiguous()
                    sixth=ans.pressure
                    with torch.no_grad():
                        self.records.append(torch.stack([ans.stationarity,ans.active.abs().mean(-1),
                            (ans.stiffness==0).float().mean(-1),influence.abs().mean((-1,-2))],1).detach())
                motion=(j@ans.twist.unsqueeze(-1)).squeeze(-1)
                err=r-motion-ans.old-b*ans.new
                signal=torch.stack([motion,ans.old,ans.new,ans.force,ans.leverage,sixth,err],-1).asinh()
            if stage==0:
                if self.kind=="outer" or variant=="mute":
                    influence=None
                    signal=logits[...,:7].tanh()
                elif variant=="swap":
                    signal=signal.roll(1,1)
                    influence=influence.roll(1,1).roll(1,2)
                z=z+self.feedback(signal)
        result=ans,self.support(z).float()
        return (*result,z) if return_state else result


class ProtectedEditor(RenderedEditor):
    def __init__(self,kind):
        super().__init__("joint")
        self.solver=ConstrainedSolver(kind)

    def inherit(self,state):
        mismatch=self.load_state_dict(state,strict=False)
        assert mismatch.missing_keys==["solver.sources.weight"] and not mismatch.unexpected_keys

    def forward(self,pair,packet,variant="live",chunk=144):
        self.solver.records.clear()
        x=torch.cat((packet["x"],packet["observed"].flatten(-2)),-1)
        return super().forward(pair,dict(packet,x=x),variant=variant,chunk=chunk)

    def summary(self):
        return torch.cat(self.solver.records,0)
