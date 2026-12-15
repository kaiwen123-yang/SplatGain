"""Cheap causal RGB-D descriptors. No per-action rasterization or supplied pose truth."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .birth import COUNT,pixels
from .cohort import Block
from .rayrisk import Pointwise


def descriptor(field,idx,views):
    if len(views)!=3 or any(a.time>=b.time for a,b in zip(views,views[1:])):
        raise ValueError("expected a time-ordered sensor triplet")
    anchor = views[-1]
    active = idx>=0
    groups = idx[active]
    scales = np.exp(field["log_scale"][active,0].astype(float))*1000
    births = np.column_stack((np.bincount(groups,minlength=COUNT),
        np.bincount(groups,weights=scales,minlength=COUNT),
        np.bincount(groups,weights=scales**2,minlength=COUNT)))
    features = []
    for frame in views:
        if frame.size!=(120,160):
            raise ValueError("invalid lattice")
        v,u = np.nonzero((frame.depth>=.12)&(frame.depth<=8.))
        z = frame.depth[v,u].astype(float)
        p = np.column_stack((u,v,np.ones(len(z))))@np.linalg.inv(frame.K).T*z[:,None]
        xx,yy,projected,ok = pixels(p@frame.pose[:3,:3].T+frame.pose[:3,3],anchor)
        key = yy[ok]//20*8+xx[ok]//20
        def count(value):
            return np.bincount(key,weights=np.asarray(value,dtype=float)[ok],minlength=COUNT)
        ref = anchor.depth[yy,xx]
        valid = (ref>=.12)&(ref<=8.)
        q = np.pad(frame.depth,1)
        neighbours = q[v[:,None]+[0,1,1,2],u[:,None]+[1,0,2,1]]
        seen = (neighbours>=.12)&(neighbours<=8.)
        gap = neighbours-z[:,None]
        hist = np.column_stack((count(np.ones_like(z)),count(z),count(z*z),
            count((seen&(gap>.10)).sum(1)),count((seen&(gap<-.10)).sum(1)),count((~seen).sum(1)),
            count(valid&(projected<ref-.1)),count(valid&(projected>ref+.1)),count(~valid),
            count(valid*np.minimum(abs(projected-ref),.5)),
            count(np.hypot(u-xx,v-yy)),count(np.minimum(np.abs(z-projected),.5))))
        features.append(np.column_stack((hist,births)))
    return np.stack(features,1).astype(np.float32)


class Direct(nn.Module):
    """One query per frame. Token mixing across the three observations only."""
    def __init__(self,mode,width=32):
        super().__init__()
        if mode not in ("time","local"):
            raise ValueError("invalid direct route")
        self.mode = mode
        self.inp = nn.Linear(15,width)
        self.pos = nn.Parameter(torch.randn(1,3,width)*.03)
        self.blocks = nn.ModuleList(Block("mlp",width,4) for _ in range(6))
        self.head = nn.Sequential(nn.LayerNorm(width*3),nn.Linear(width*3,12))
        self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.mix = nn.ModuleList(Pointwise(width) if mode=="local" else
                                 nn.MultiheadAttention(width,4,batch_first=True) for _ in range(3))

    def forward(self,x,c):
        z = self.inp(x.flatten(0,1).log1p())+self.pos
        for i,block in enumerate(self.blocks):
            z = block(z,None)
            if i%2:
                a = self.norm[i//2](z)
                m = self.mix[i//2]
                z = z+(m(a) if self.mode=="local" else m(a,a,a,need_weights=False)[0])
        value = F.softplus(self.head(z.flatten(1))).reshape(*c.shape,6,2)
        return value.masked_fill((c==0)[...,None,None],0.)
