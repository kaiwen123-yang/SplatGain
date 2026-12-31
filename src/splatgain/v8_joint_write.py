"""Commit one estimated camera per exposure, every associated newborn and per-ID old edits."""
import torch

from .v8_residual import ProtectedEditor,ConstrainedSolver
from .v8_bound import interval,solve as fixed_gap
from .v8_owned_solve import solve
from .v8_write_pose import limited,pose_step
from .v8_birth import lift
from .v8_apply import aggregate

KINDS=("joint","plain","outer","pool","gap","single","unpaired")


class SourceSolver(ConstrainedSolver):
    def __init__(self,kind):
        if kind not in KINDS:
            raise ValueError("invalid owner-aware control")
        super().__init__(kind if kind in ("plain","pool","outer")else"odds")
        self.policy=kind
        self.cycles=3

    def forward(self,packet,variant="live"):
        r,j,x=packet["r"],packet["j"],packet["x"]
        extra=packet["observed"]
        lo,hi=interval(extra)
        with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda):
            z=self.input(torch.cat([x,r[...,None],j,r[...,None]],-1))+self.sources(extra.flatten(-2))
            bias=None
            checks=[]
            for i,block in enumerate(self.blocks):
                z=block(z,self.kind,bias if variant!="nobias" else None)
                if i not in (2,5):
                    continue
                logits=self.precision[i//3](z).float()
                with torch.autocast(device_type=x.device.type,enabled=False):
                    v=logits.sigmoid()
                    w=.03+2.*v[...,0]
                    lam=.08+6.*v[...,1]
                    mu=.12+4.*v[...,2]
                    prior=v[...,3]
                    D=.15+15.*v[...,4:].mean(1)
                    if self.policy=="gap":
                        ans=fixed_gap(r,j,r,w,lam,mu,prior,D,lo,hi,
                                      w*(.65+1.3*extra[...,0,0]+.4*extra[...,1,0]),movable=variant!="fixed")
                        bias=2.*torch.tanh(20.*ans.odds)
                        last=ans.pressure
                        remaining=ans.stationarity
                    else:
                        steps=0 if self.policy=="single"else self.cycles
                        if "reference_factor" in packet:
                            from .v8_reference_factor import centered
                            ans=centered(r,j,w,lam,mu,prior,D,lo,hi,packet["reference_factor"],
                                         steps=steps,movable=variant!="fixed")
                        else:
                            ans=solve(r,j,w,lam,mu,prior,D,lo,hi,steps=steps,movable=variant!="fixed")
                        off=ans.cross-torch.diag_embed(ans.cross.diagonal(dim1=-2,dim2=-1))
                        bias=3.*torch.tanh(12.*off)
                        last=ans.leave_out
                        remaining=ans.relative_update
                    movement=(j@ans.twist.unsqueeze(-1)).squeeze(-1)
                    error=(1.-ans.new)*(r-movement-ans.old)
                    signals=torch.stack([movement,ans.old,ans.new,ans.force,ans.leverage,last,error],-1).asinh()
                    if variant=="transpose":
                        bias=bias.transpose(-1,-2).contiguous()
                    checks.append(torch.stack([remaining.detach(),bias.detach().abs().mean((-1,-2)),
                                               ans.new.detach().mean(1)],1))
                if i==2:
                    if self.policy=="outer"or variant=="mute":
                        bias=None
                        signals=logits[...,:7].tanh()
                    if variant=="swap":
                        bias=bias.roll(1,1).roll(1,2)
                        signals=signals.roll(1,1)
                    z=z+self.feedback(signals)
            return ans,self.support(z).float(),z,torch.cat(checks)


def moved(base,pose):
    """The only geometric change of a new point is its own camera action."""
    p,q=lift(pose,base["owner"],base["centre"],base["normal"])
    return torch.cat([p,q,base["b"][:,7:]],1)


def correct(base,shift):
    ids=base["packet"]["camera"][:,0]
    twists=shift.new_zeros((len(base["pose"]),6)).index_copy(0,ids,limited(shift))
    return pose_step(base["pose"],twists)


class JointWriter(ProtectedEditor):
    def __init__(self,kind):
        super().__init__("odds")
        self.solver=SourceSolver(kind)

    def forward(self,record,variant="live"):
        batch=record["packet"]
        sol,logits,h,checks=self.solver(batch,variant)
        with torch.autocast(device_type=h.device.type,dtype=torch.bfloat16,enabled=h.is_cuda):
            coeff=self.action(h).float().tanh()
        shift=sol.twist
        if variant=="reverse":
            shift=-shift
        if variant=="wrongcamera":
            shift=shift.roll(1,0)
        if variant=="surface":
            shift=shift*0.
        pose=correct(record,shift)
        a=record["a"]
        b=moved(record,pose)
        if variant=="omit_owner":
            b=record["b"]
        x=batch["x"]
        prob=logits.sigmoid()
        result=[]
        magnitudes=[]
        for layer,g in enumerate((a,b)):
            idx=batch["ids"][...,layer]
            c=coeff[...,6*layer:6*layer+6]
            weight=prob[...,layer]
            u=sol.new if layer else 1.-sol.new
            if layer:
                # New centres are lifted only once. The remaining channels can
                # change visibility and appearance at nominated locations.
                delta=torch.zeros_like(batch["normal"])
            else:
                distance=.06*sol.old.clamp(-1.,1.)*batch["slope"]*weight*(.50+.50*c[...,0])
                delta=distance[...,None]*batch["normal"]
            scaling=.60*c[...,1:3]
            opacity=.35*c[...,3]+.24*(u-.5)+.08*(weight-.5)
            self_rgb=x[...,20*layer:20*layer+3]
            colour=.25*c[...,4:5]*(x[...,41:44]-self_rgb)+.50*c[...,5:6]*(x[...,20*layer+13:20*layer+16]-self_rgb)
            change=torch.cat([delta,scaling,opacity[...,None],colour],-1)
            if variant=="misplace":
                change=change.roll(1,1)
            if (variant=="camera"or (variant=="oldonly"and layer==1)
                    or (variant=="newonly"and layer==0)):
                change=change*0.
            magnitudes.append(change.square().mean())
            d,_=aggregate(idx,change,len(g))
            result.append(torch.cat([g[:,:3]+d[:,:3],g[:,3:7],
                            g[:,7:9]*d[:,3:5].exp(),g[:,9:10],(g[:,10:11]+d[:,5:6]).clamp(0.,1.),
                            (g[:,11:]+d[:,6:9]).clamp(0.,1.)],1))
        return result,pose,sum(magnitudes),checks


def pair_error(a,b):
    translation=(a[:,:3,3]-b[:,:3,3]).square().sum(-1)/.020**2
    rotation=(a[:,:3,:3]-b[:,:3,:3]).square().sum((-1,-2))/(2.*.010**2)
    return translation.mean(),rotation.mean()
