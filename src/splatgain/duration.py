"""Causal retain/restore decision, separate from whether an action is proposed."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .retention import evidence,DIM


class Value(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DIM,32),nn.GELU(),nn.Linear(32,32),
                                 nn.GELU(),nn.Linear(32,2))

    def forward(self,x):
        z = torch.log1p(x)
        p = F.softplus(self.net(z))
        return p[...,0]-p[...,1],p


@dataclass
class Widening:
    birth: int
    ids: np.ndarray
    groups: np.ndarray
    scales: np.ndarray
    hits: np.ndarray
    middle: np.ndarray


def remember(i,field,groups,hits,code,radius):
    ids = np.flatnonzero(code==6)
    if not len(ids):
        return None
    g = groups[ids]
    if np.any(g<0):
        raise ValueError("non-candidate")
    return Widening(i,ids,g,field["log_scale"][ids].copy(),hits[ids].copy(),radius[g]>.025)


@torch.no_grad()
def advance(active,i,field,hits,view,kind,model=None):
    if kind not in ("one","tier","permanent","learned","outer","inner","cap2","immediate","vote",
                    "unbounded","middle2","middle3"):
        raise ValueError("unknown retention mode")
    if not active:
        return field,[],0,0
    if kind in ("permanent","unbounded"):
        return field,active,0,0
    use = kind not in ("one","tier","middle2","middle3")
    decisions,rows = [],[]
    for old in active:
        if old.birth>=i:
            raise ValueError("future cohort")
        if use:
            rows.append(evidence(field,old.ids,old.groups,old.scales,old.hits,hits,view,i-old.birth))
    if use:
        if model is None:
            raise ValueError("missing value model")
        v,_ = model(torch.from_numpy(np.stack(rows)))
        if not torch.isfinite(v).all():
            raise FloatingPointError("invalid forecast")
        decisions = (v>0).numpy()
    result,retired,considered = [],0,0
    for j,old in enumerate(active):
        if not np.array_equal(field["ids"][old.ids],old.ids):
            raise ValueError("immutable ID drift")
        considered += len(old.ids)
        if kind=="tier":
            keep = ~old.middle
        elif kind in ("middle2","middle3"):
            keep = (~old.middle)|(i-old.birth<int(kind[-1]))
        elif kind=="one":
            keep = np.zeros(len(old.ids),bool)
        else:
            keep = decisions[j,old.groups]
            if kind=="outer":
                keep = keep|~old.middle
            if kind=="inner":
                keep = keep&~old.middle
            if kind=="cap2":
                keep = (~old.middle)|(keep & (i-old.birth<2))
        if not keep.all():
            if not retired:
                field = dict(field,log_scale=field["log_scale"].copy())
            field["log_scale"][old.ids[~keep]] = old.scales[~keep]
            retired += int((~keep).sum())
        if keep.any():
            result.append(Widening(old.birth,old.ids[keep],old.groups[keep],old.scales[keep],
                                    old.hits[keep],old.middle[keep]))
    return field,result,retired,considered
