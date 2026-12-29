"""Internal and terminal camera / physical visible-contributor / new-surface elimination."""
import torch
from .v7_cavity import solve
from .v7_material import MaterialUpdate
from .v7_system import conditional


def network_links(b,raw,weights,variant):
    # Calibrate the three residual families using the competing explanations.
    # A site that looks like a missing surface must not force the camera to chase the old peak.
    w,q,link,lo,ln=weights
    keep,cam,old,new=raw[...,:4].softmax(-1).unbind(-1)
    w=w*(.55+1.10*cam+.45*keep)[...,None]
    q=q*(.55+1.35*old+.45*keep)[...,None]
    link=link*(.42+1.4*cam+.45*keep)
    if variant=="retain":
        q=q*0.
        lo=lo+5000.
    if variant=="nobirth":
        ln=ln+5000.
    return w,q,link,lo,ln


class GraphUpdate(MaterialUpdate):
    def __init__(self,kind="joint",mode="native"):
        super().__init__("joint"if kind=="shuffled"else kind)
        self.disorder=kind=="shuffled"
        self.mode=mode

    def identity(self,b):
        if self.disorder:
            return dict(b,id=b["id"].roll(17,1))
        return b

    def feedback(self,b,z,raw,weights,prior,fixed,variant):
        t=network_links(b,raw,weights,variant)
        result=solve(self.identity(b),t,prior,leave=True,fixed=fixed,mode=self.mode)
        alt,old,V=result["other"],result["old"],result["variance"]
        # Each hypothesis is scored after physically removing this complete site.
        # A cross-view old displacement supports an old edit if it agrees with the local fit.
        energy,u,v=conditional(b,t,alt)
        variance=V[...,6,6].clamp_min(0.)
        discrepancy=(u-old[...,None]).square()/(1.+variance[...,None])
        energy=energy+.65*discrepancy*b["match"][...,None]
        innovation=(b["L"]*alt).sum(-1)-old
        L=torch.cat([b["L"],-torch.ones_like(old[...,None])],-1)
        uncertainty=((L[...,None,:]@V@L[...,:,None])[...,0,0]).clamp_min(0.)
        score=(b["resid"]-innovation)/torch.sqrt(1.+uncertainty)
        residual=b["obs"]-(b["J"]*alt[...,None,:]).sum(-1)
        msg=torch.cat([alt,old[...,None],result["v"][...,None],result["x"][:,None]-alt,
                  (energy-energy[...,:1]).asinh(),energy.asinh(),u,v,innovation[...,None],score[...,None],
                  residual.asinh(),variance.log1p()[...,None],uncertainty.log1p()[...,None]],-1)
        assert msg.shape[-1]==40
        return msg,energy

    def terminal(self,b,z,raw,weights,prior,fixed,variant):
        data=self.identity(b)
        t=network_links(b,raw,weights,variant)
        solution=solve(data,t,prior,fixed=fixed,mode=self.mode)
        a=b["main"].clamp(0.,1.)*b["match"]
        ids=data["id"].flatten()
        mass=a.new_zeros(len(b["g"])).index_add(0,ids,a.flatten())
        old=raw[...,:4].softmax(-1)[...,2]
        amount=a.new_zeros(len(b["g"])).index_add(0,ids,(a*old).flatten())
        uptake=amount/mass.clamp_min(.01)
        world=(solution["delta"],uptake,mass)
        v=solution["v"]
        # MaterialUpdate.field uses a single shared 3D displacement per atom.
        return solution["x"],torch.stack([v*0.,v],-1),world
