"""Experimental stateful edits. Each group of three accepted sensor frames is consumed once."""
from dataclasses import replace
from time import perf_counter
import numpy as np
import torch

from .birth import MENU, regions, apply, assignment, statistics, witnesses
from .cohort import rule,choose
from .footprint import balanced,budget,radius,opening
from .real.sequence import Frame,digest
from .reliability import Measurement,support
from .stream import RGBDStream


class EditedStream:
    def __init__(self, policy, backend, *, model=None, shadow=False, shared=False,guard="free",graph=None,
                 encoder=None):
        if policy not in ("keep","wide","geometry","network") or ((policy=="network")!=(model is not None)):
            raise ValueError("expected a fixed control or a fitted model")
        if backend.blur_var!=.09/16:
            raise ValueError("require a stride-4 matched projection")
        if guard not in ("free","r25","switch","backup","margin","periodic","bounded") or (guard!="free" and (
                (shadow and policy!="network") or policy not in ("network","wide") or not shared)):
            raise ValueError("a guard requires shared rendering on a live network or wide arm")
        self.guard = guard
        self.previews = []
        self.stream = RGBDStream(stride=4,max_additions=3072)
        self.model,self.backend,self.policy,self.shadow = model,backend,policy,shadow
        self.graph = graph
        self.encoder = encoder
        if encoder is not None and (policy!="network" or graph is not None or guard not in ("free","r25","periodic","bounded")):
            raise ValueError("direct observation encoding needs a standalone model and a compatible guard")
        if guard=="periodic" and (encoder is None or shadow):
            raise ValueError("periodic checks use direct live observations")
        self.permit = False
        if graph is not None and policy!="network":
            raise ValueError("a graph is only used for network decisions")
        self.observations = []
        self.batch = []
        self.first = 0
        self.proposals = 0
        self.original = None
        self.shared = None
        if shared:
            from .multidepth import MultiDepth
            self.shared = MultiDepth(backend)

    def field(self):
        return {k:v.numpy() for k,v in vars(self.stream.mapper.field).items()}

    def features(self,field,idx,anchor):
        if self.encoder is not None:
            return torch.from_numpy(self.encoder(field,idx,[v for v,_ in self.batch]))[None]
        axis = anchor.pose[:3,:3]
        if self.shared is None:
            trials = {k:apply(field,np.where(idx>=0,i,0),axis) for i,k in enumerate(MENU)}
        rows = []
        for view,weight in self.batch:
            if self.shared is None:
                z = {k:self.backend(f,view.K,view.pose,view.size)[0][...,5].copy() for k,f in trials.items()}
            else:
                z = self.shared(field,idx,axis,view)
            a,b = statistics(view,anchor,weight,z)
            rows.append(np.column_stack((a,b.reshape(48,-1))))
        return torch.from_numpy(np.stack(rows,1).astype(np.float32))[None]

    def refresh(self,field,idx,anchor):
        """Raw expansion balance, computed once per three decision groups."""
        def counts(h,view):
            y,x,_ = witnesses(view,anchor)
            z = view.depth[y,x].astype(float)
            d = self.shared(h,idx[:len(h["ids"])],anchor.pose[:3,:3],view)
            old = np.abs(z-d["keep"][y,x])<=.10
            new = np.abs(z-d["wide"][y,x])<=.10
            return np.array([(~old&new).sum(),(old&~new).sum(),0,0,0,0,0,0])
        past = sum(counts(h,v) for h,(v,_) in zip(self.previews,self.batch[1:],strict=True))
        post = sum(counts(field,v) for v,_ in self.batch)
        self.previews.clear()
        self.permit,mass = opening(past,post)
        self.permit = bool(self.permit)
        return dict(balance=balanced(past,post),mass=mass)

    @torch.no_grad()
    def push(self,sensor):
        # SeedMap.update concatenates fresh arrays before modifying centres or RGB.
        # Keep just two immutable views until the group commits.
        delayed = self.guard in ("switch","backup","margin")
        check = self.guard=="periodic" and self.proposals%3==0
        before = self.field() if (delayed or check) and self.batch else None
        row = self.stream.push(sensor)
        if not row["committed"]:
            return row
        start = perf_counter()
        K = np.array(sensor.K,float)
        K[:2,2] -= 1.
        K[:2] /= 4
        view = Frame(sensor.uid,sensor.time,K,np.array(row["pose"]),
                     sensor.rgb[1::4,1::4],sensor.depth[1::4,1::4])
        obs = Measurement(view.time,view.K,view.pose,view.depth)
        weight = None
        if (self.policy in ("geometry","network") and self.encoder is None) or delayed:
            weight = support(obs,self.observations)[...,-1]
            self.observations = (self.observations+[obs])[-3:]
        self.batch.append((view,weight))
        if before is not None:
            self.previews.append(before)
        row["support_ms"] = (perf_counter()-start)*1000
        if len(self.batch)!=3:
            return row
        start = perf_counter()
        field = self.field()
        n = len(field["ids"])
        idx = regions(field,self.first,view)
        count = torch.from_numpy(np.bincount(idx[idx>=0],minlength=48))[None]
        elapsed = 0.
        extra = {}
        if self.policy=="keep":
            actions = np.zeros(48,int)
        elif self.policy=="wide" and not delayed:
            actions = (count[0].numpy()>0).astype(int)*6
        else:
            probe = dict(field)
            if self.shadow:
                # Same correspondences and centres. Restore only the original covariances
                # and peak opacities in the diagnostic branch, never in the stored map.
                for k in ("orientation","log_scale","opacity_logit"):
                    v = field[k]
                    probe[k] = np.concatenate((self.original[k],v[self.first:])) if self.first else v.copy()
                self.original = {k:probe[k] for k in ("orientation","log_scale","opacity_logit")}
            x = self.features(probe,idx,view)
            if self.graph is not None:
                t = perf_counter()
                local,edge = self.graph(probe,idx,view)
                graph_inputs = (torch.from_numpy(local)[None],torch.from_numpy(edge)[None])
                extra["graph_ms"] = 1000*(perf_counter()-t)
            else:
                graph_inputs = ()
            t = perf_counter()
            if self.policy=="wide":
                actions = (count[0].numpy()>0).astype(int)*6
            elif self.model is None:
                score = rule(x)
            else:
                pred = self.model(x,count,*graph_inputs)
                score = pred[...,0]-pred[...,1]
            if self.policy!="wide":
                actions = choose(score,count)[0].numpy()
            elapsed = 1000*(perf_counter()-t)
        if delayed:
            past = np.zeros(8)
            for old,(v,w) in zip(self.previews,self.batch[1:],strict=True):
                if self.shadow:
                    # Restore old birth parameters only. Centres and RGB remain
                    # at the pre-update time, and unborn IDs remain inaccessible.
                    old = dict(old,**{k:a[:len(old["ids"])] for k,a in self.original.items()})
                z = self.shared(old,idx[:len(old["ids"])],view.pose[:3,:3],v)
                past += statistics(v,view,w,z)[1][:,5].sum(0)
            current = x[0,...,-8:].double().sum((0,1)).numpy()
            balance = balanced(past,current)
            extra.update(balance=balance,proposed="".join(map(str,actions)))
            allow = balance>0
            if self.guard=="margin" and self.proposals==0:
                allow,mass = opening(past,current)
                extra.update(mass=mass,allowed=bool(allow))
            if not allow:
                actions = (choose(rule(x),count)[0].numpy() if self.guard=="backup" else
                           budget(actions,np.zeros(48,bool)))
            self.previews.clear()
        elif self.guard=="r25":
            extra.update(proposed="".join(map(str,actions)))
            actions = budget(actions,radius(field,idx)<=.025)
        elif self.guard=="bounded":
            valid = radius(field,idx)<=.025
            extra.update(proposed="".join(map(str,actions)),allowed="".join(map(str,valid.astype(int))))
            actions = np.where(valid,actions,0)
        elif self.guard=="periodic":
            if check:
                extra.update(self.refresh(field,idx,view))
            extra.update(proposed="".join(map(str,actions)),allowed=self.permit)
            if not self.permit:
                actions = np.zeros_like(actions)
        code = assignment(idx,actions)
        updated = apply(field,code,view.pose[:3,:3])
        if self.policy!="keep":
            mapper = self.stream.mapper
            mapper.field = replace(mapper.field,**{k:torch.from_numpy(updated[k])
                                   for k in ("log_scale","orientation","opacity_logit")})
        row["edit"] = dict(**extra,actions="".join(map(str,actions)),cohort=digest(idx),
                           assigned=int(np.sum(code>0)),network_ms=elapsed,
                           decision_ms=1000*(perf_counter()-start))
        self.first = n
        self.batch.clear()
        self.proposals += 1
        return row
