"""On-demand surface expert. Local ranking completes before any extra point work."""
from dataclasses import dataclass,replace
from time import perf_counter

import numpy as np
import torch

from .birth import regions,assignment,apply
from .direct import descriptor
from .expiry import active_codes
from .footprint import radius
from .hard import decide,score
from .opportunity import pick
from .real.sequence import Frame,digest
from .selection import initial,select
from .surfaces import surfaces


@dataclass(frozen=True)
class Policy:
    mode: str
    route: str = "mixed"
    objective: str = "mean"
    intervention: str = "normal"
    fraction: float = .25
    lifetime: str = "always"
    bounded: bool = False
    careful: bool = False
    tiered: bool = False


class Refinement:
    """Operate on one trajectory at a time. Only observed map state is retained."""
    def __init__(self,policy,seed,base=None,expert=None,router=None):
        if policy.mode!="keep" and base is None:
            raise ValueError("local baseline required")
        if (policy.mode not in ("keep","base"))!=(expert is not None):
            raise ValueError("expert mismatch")
        self.cfg,self.seed,self.base,self.expert = policy,seed,base,expert
        self.router = router
        if (policy.route in ("regret","harm","utility"))!=(router is not None):
            raise ValueError("router mismatch")
        if policy.tiered and (policy.bounded or policy.lifetime!="age1"):
            raise ValueError("tiered editing uses a one-batch lease only in the outer band")
        self.first = self.index = 0
        self.window,self.expanding = [],[]

    def expire(self,field,counts):
        alive,retired = [],0
        for birth,pts,original,hits in self.expanding:
            old = np.full(len(pts),6)
            age = np.full(len(pts),self.index-birth)
            preserve = active_codes(old,age,counts[pts]-hits,self.cfg.lifetime)==6
            if not preserve.all():
                if not retired:
                    field = dict(field,log_scale=field["log_scale"].copy())
                field["log_scale"][pts[~preserve]] = original[~preserve]
                retired += int((~preserve).sum())
            if preserve.any():
                alive.append((birth,pts[preserve],original[preserve],hits[preserve]))
        self.expanding = alive
        return field,retired

    @torch.no_grad()
    def choose(self,field,idx,c,view):
        m = self.cfg
        detail = dict(local_ms=0.,expert_ms=0.,surface_ms=0.,selected=[],changed=0)
        if m.mode=="keep":
            return np.zeros(48,int),detail
        start = perf_counter()
        x = descriptor(field,idx,self.window)
        rates = self.base(torch.from_numpy(x)[None],torch.from_numpy(c)[None])[0].numpy()
        proposal,gap = initial(rates,c)
        before = proposal.copy()
        which = np.array([],int)
        if self.router is not None:
            predicted = self.router(torch.from_numpy(x),torch.from_numpy(rates))
            which = pick(predicted,torch.from_numpy(c),m.route,m.fraction).numpy()
        elif self.expert is not None:
            which = select(x,c,gap,m.route,m.fraction,self.seed,self.index)
        detail.update(local_ms=(perf_counter()-start)*1000,selected=which.tolist(),
                      local="".join(map(str,before)))
        if len(which):
            start = perf_counter()
            t = surfaces(field,idx,view,which)
            detail["surface_ms"] = (perf_counter()-start)*1000
            start = perf_counter()
            inputs = torch.from_numpy(x[which]),torch.from_numpy(t)
            if hasattr(self.expert,"adjust"):
                chosen = self.expert.adjust(*inputs,torch.from_numpy(rates[which]),
                                            m.intervention,m.careful).numpy()
            else:
                p = self.expert(*inputs,m.intervention)
                if not torch.isfinite(p).all():
                    raise FloatingPointError("nonfinite action estimate")
                chosen = decide(p,m.objective).numpy()
                if m.careful:
                    v = np.column_stack((np.full(len(which),.1),score(p,m.objective).numpy()))
                    advantage = v.max(1)-v[np.arange(len(which)),before[which]]
                    chosen = np.where(advantage>.05,chosen,before[which])
            proposal[which] = chosen
            detail["expert_ms"] = (perf_counter()-start)*1000
        detail["changed"] = int(np.sum(proposal!=before))
        if m.bounded:
            proposal[radius(field,idx)>.025] = 0
        return proposal,detail

    def update(self,mapper,frame,pose):
        K = frame.K.copy()
        K[:2,2] -= 1.
        K[:2] /= 4
        v = Frame(frame.uid,frame.time,K,pose,frame.rgb[1::4,1::4],frame.depth[1::4,1::4])
        self.window.append(v)
        if len(self.window)<3:
            return None
        start = perf_counter()
        raw = {k:t.numpy() for k,t in vars(mapper.field).items()}
        field,retired = self.expire(raw,mapper.counts)
        idx = regions(field,self.first,v)
        c = np.bincount(idx[idx>=0],minlength=48)
        command,detail = self.choose(field,idx,c,v)
        lease = np.ones(48,bool)
        if self.cfg.tiered:
            r = radius(field,idx)
            lease = r>.025
            command[(r>.050)|(lease&(command!=6))] = 0
        code = assignment(idx,command)
        if self.cfg.lifetime!="always":
            pts = np.flatnonzero((code==6)&np.r_[lease,False][idx])
            if len(pts):
                self.expanding.append((self.index,pts,field["log_scale"][pts],mapper.counts[pts]))
        if self.cfg.mode!="keep":
            values = apply(field,code,v.pose[:3,:3])
            mapper.field = replace(mapper.field,**{k:torch.from_numpy(values[k])
                             for k in ("log_scale","orientation","opacity_logit")})
        self.first = len(idx)
        self.index += 1
        self.window.clear()
        return dict(**detail,actions="".join(map(str,command)),cohort=digest(idx),retired=retired,
                    decision_ms=(perf_counter()-start)*1000)
