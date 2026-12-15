"""Seed-level sensitivity check. All networks see the same current edited map."""
import torch
from torch import nn
from .cohort import choose


class Committee(nn.Module):
    def __init__(self,members,mode):
        super().__init__()
        if mode not in ("average","unanimous") or len(members)!=3:
            raise ValueError("choose a combination of three networks")
        self.members = nn.ModuleList(members)
        self.mode = mode

    def forward(self,x,counts):
        predictions = torch.stack([m(x,counts) for m in self.members])
        estimate = predictions.mean(0)
        if self.mode=="average":
            return estimate
        decisions = choose(predictions[...,0]-predictions[...,1],counts[None])
        same = (decisions==decisions[:1]).all(0)
        return estimate.masked_fill(~same[...,None,None],0.)
