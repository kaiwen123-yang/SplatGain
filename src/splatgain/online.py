"""Online selective policy. Fields are changed only on observed, disjoint birth groups."""
from dataclasses import replace
from time import perf_counter
import numpy as np
import torch

from .allocation import project
from .callvalue import route,estimate_cost
from .duration import advance,remember
from .real.sequence import Frame,digest
from .selection import initial,conflict
from .direct import descriptor
from .footprint import radius
from .birth import assignment,apply,regions
from .hard import decide


class StreamPolicy:
    def __init__(self,networks,probe,seed,config,lifetime):
        self.nets,self.probe,self.seed = networks,probe,seed
        self.policy,self.kind,self.intervention = config
        self.life = lifetime
        self.active = []
        self.window = []
        self.index,self.first = 0,0

    def positions(self,x,prior,r,c,n):
        tag = self.policy
        if tag=="base":
            return np.array([],int)
        active = np.flatnonzero(c>0)
        size = int(np.ceil(.25*len(active)))
        if tag=="full":
            return active
        if tag=="fixed_random":
            return np.sort(np.random.default_rng(np.random.SeedSequence([self.seed,self.index,2056])).choice(
                active,size,replace=False))
        if tag=="fixed_conflict":
            v = conflict(x)
        elif tag.startswith("hurdle"):
            b = self.nets["hurdle"](torch.from_numpy(x),torch.from_numpy(prior),
                 torch.from_numpy(r.astype(np.float32)))[0].numpy()
            price = {"hurdle":0.,"hurdle_low":.0025,"hurdle_charge":.025}[tag]
            return route(b,c,n,self.nets["cost"],price=price)
        elif tag=="fixed_regret":
            p = self.nets["upper"](torch.from_numpy(x),torch.from_numpy(prior)).numpy()
            v = p[:,:2].mean(1)
        else:
            source = tag if tag in ("raw","consensus","agree") else "joint"
            b = self.nets["gates"][source](torch.from_numpy(x),torch.from_numpy(prior),
                                          torch.from_numpy(r.astype(np.float32))).numpy()
            if tag!="fixed":
                price = {"no_price":0.,"discount":.0025}.get(tag,.025)
                return route(b,c,n,self.nets["cost"],tag,price)
            v = (b[:,0,:,0]-b[:,0,:,1]).mean(1)
        return np.sort(active[np.argsort(-v[active],kind="stable")[:size]])

    @torch.no_grad()
    def update(self,mapper,item,T):
        K = item.K.copy()
        K[:2,2] -= 1
        K[:2] /= 4
        view = Frame(item.uid,item.time,K,T,item.rgb[1::4,1::4],item.depth[1::4,1::4])
        self.window.append(view)
        if len(self.window)<3:
            return None
        start = perf_counter()
        f = {k:v.numpy() for k,v in vars(mapper.field).items()}
        value = self.nets["values"].get("learned" if self.life in ("inner","outer","cap2") else self.life)
        f,self.active,retired,considered = advance(self.active,self.index,f,mapper.counts,view,self.life,value)
        before = perf_counter()
        g = regions(f,self.first,view)
        c = np.bincount(g[g>=0],minlength=48)
        r = radius(f,g)
        x = descriptor(f,g,self.window)
        prior = self.nets["base"](torch.from_numpy(x)[None],torch.from_numpy(c)[None])[0].numpy()
        local,_ = initial(prior,c)
        proposed = local.copy()
        tick = perf_counter()
        ids = self.positions(x,prior,r,c,len(g))
        ready = perf_counter()
        geometry,forward = 0.,0.
        if len(ids):
            tokens,_ = self.probe(f,g,self.window,ids)
            now = perf_counter()
            v = self.nets["experts"][self.kind](torch.from_numpy(x[ids]),torch.from_numpy(tokens),
                                               self.intervention)
            if not torch.isfinite(v).all():
                raise FloatingPointError("invalid forecast")
            proposed[ids] = decide(v).numpy()
            geometry = (now-ready)*1000
            forward = (perf_counter()-now)*1000
        chosen = proposed if self.life=="unbounded" else project(proposed,r)
        reference = local if self.life=="unbounded" else project(local,r)
        code = assignment(g,chosen)
        old = remember(self.index,f,g,mapper.counts,code,r)
        if old is not None and self.life not in ("permanent","unbounded"):
            self.active.append(old)
        branch = apply(f,code,T[:3,:3])
        mapper.field = replace(mapper.field,**{k:torch.from_numpy(branch[k])
                             for k in ("log_scale","orientation","opacity_logit")})
        self.window.clear()
        self.index += 1
        self.first = len(g)
        timing = dict(decision_ms=(perf_counter()-start)*1000,retention_ms=(before-start)*1000,
                      local_ms=(tick-before)*1000,selection_ms=(ready-tick)*1000,geometry_ms=geometry,
                      expert_ms=forward,predicted_ms=estimate_cost(self.nets["cost"],len(g),len(ids)))
        return dict(actions="".join(map(str,chosen)),local="".join(map(str,local)),
                    changed=int(np.count_nonzero(chosen!=reference)),groups=ids.tolist(),
                    cohort=digest(g),retired=retired,considered=considered,timing=timing)
