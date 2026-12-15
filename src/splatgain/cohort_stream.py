"""Experimental stateful edits. Each group of three accepted sensor frames is consumed once."""
from dataclasses import replace
from time import perf_counter
import numpy as np
import torch

from .birth import MENU, regions, apply, assignment, statistics
from .cohort import rule,choose
from .real.sequence import Frame,digest
from .reliability import Measurement,support
from .stream import RGBDStream


class EditedStream:
    def __init__(self, policy, backend, *, model=None, shadow=False, shared=False):
        if policy not in ("keep","wide","geometry","network") or ((policy=="network")!=(model is not None)):
            raise ValueError("expected a fixed control or a fitted model")
        if backend.blur_var!=.09/16:
            raise ValueError("require a stride-4 matched projection")
        self.stream = RGBDStream(stride=4,max_additions=3072)
        self.model,self.backend,self.policy,self.shadow = model,backend,policy,shadow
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

    @torch.no_grad()
    def push(self,sensor):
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
        if self.policy in ("geometry","network"):
            weight = support(obs,self.observations)[...,-1]
            self.observations = (self.observations+[obs])[-3:]
        self.batch.append((view,weight))
        row["support_ms"] = (perf_counter()-start)*1000
        if len(self.batch)!=3:
            return row
        start = perf_counter()
        field = self.field()
        n = len(field["ids"])
        idx = regions(field,self.first,view)
        count = torch.from_numpy(np.bincount(idx[idx>=0],minlength=48))[None]
        elapsed = 0.
        if self.policy=="keep":
            actions = np.zeros(48,int)
        elif self.policy=="wide":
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
            t = perf_counter()
            if self.model is None:
                score = rule(x)
            else:
                pred = self.model(x,count)
                score = pred[...,0]-pred[...,1]
            actions = choose(score,count)[0].numpy()
            elapsed = 1000*(perf_counter()-t)
        code = assignment(idx,actions)
        updated = apply(field,code,view.pose[:3,:3])
        if self.policy!="keep":
            mapper = self.stream.mapper
            mapper.field = replace(mapper.field,**{k:torch.from_numpy(updated[k])
                                   for k in ("log_scale","orientation","opacity_logit")})
        row["edit"] = dict(actions="".join(map(str,actions)),cohort=digest(idx),
                           assigned=int(np.sum(code>0)),network_ms=elapsed,
                           decision_ms=1000*(perf_counter()-start))
        self.first = n
        self.batch.clear()
        self.proposals += 1
        return row
