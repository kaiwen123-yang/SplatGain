"""A sparse, lossless record for independent audit of committed materialized edits."""
from dataclasses import dataclass
from copy import copy
import numpy as np
import torch

from .anisotropic import Gaussians
from .v3_learn_data import packed


@dataclass(frozen=True)
class Patch:
    source: np.ndarray
    moved: np.ndarray
    attr: np.ndarray
    removed: np.ndarray
    split: np.ndarray

    @classmethod
    def capture(cls, state, model, gather, touched):
        n = len(state.uid)
        g = np.asarray(gather, dtype=np.int64)
        hist = np.bincount(g, minlength=n)
        removed = np.flatnonzero(hist==0)
        split = g[n-len(removed):]
        ids = np.asarray(touched, np.int64)
        ids = np.unique(np.r_[ids,removed,split])
        moved = ids[hist[ids]>0]
        take = moved - np.searchsorted(removed,moved)
        take = np.r_[take, np.arange(len(g)-len(split),len(g))]
        sub = Gaussians(**{k:v[take] for k,v in vars(model.field).items()})
        return cls(state.uid[ids], moved, packed(sub).numpy(), removed, split)

    def apply(self, state):
        match = np.unique(np.r_[self.moved,self.removed])
        if not np.array_equal(state.uid[match],self.source):
            raise ValueError('edit identities do not match')
        keep = np.ones(len(state.uid),bool)
        keep[self.removed] = False
        g = np.r_[np.flatnonzero(keep),self.split]
        dst = np.r_[self.moved-np.searchsorted(self.removed,self.moved),
                    np.arange(len(g)-len(self.split),len(g))]
        p = torch.from_numpy(self.attr)
        out = copy(state.model)
        out.counts = state.model.counts[g]
        data = {k:v[g] for k,v in vars(state.model.field).items()}
        data['ids'] = torch.arange(len(g))
        for key, value in [('center',p[:,:3]), ('orientation',p[:,3:12].reshape(-1,3,3)),
                           ('log_scale',p[:,12:15]), ('opacity_logit',p[:,15]), ('rgb',p[:,16:])]:
            data[key][dst] = value
        out.field = Gaussians(**data)
        return state.apply(out,g)
