"""One legal UID edit vs exact abstention, with future sensor-only correction and damage."""
from pathlib import Path
import sys,os
from copy import copy
import numpy as np
import cv2
import torch
from experiments.v3k_forks import frames,load,panel
from experiments.v3h_learn_pair_render import image
from experiments.v3h_learn_train import atomic
from experiments.v3h_stream_report import read
from experiments.v3i_learn_train import revise
from splatgain.v3_learn_data import TRAIN,packed,write_ready
from splatgain.v3l_learn import packet
from splatgain.seedmap import SeedMap


def measure(im,view):
    a=im[...,4].clamp(0,1)
    depth=im[...,3]/a.clamp_min(.0001)
    truth=view['obs'][...,3]
    mask=view['inside'].bool()&(truth>=.3)&(truth<=8.)
    err=(depth-truth).abs()
    hit=a>=.5
    cost=torch.where(hit,err.clamp(max=1.),1.)
    good=hit&(err<=.10)
    rgb=im[...,:3]+.05*(1.-a[...,None])
    photo=(rgb-view['obs'][...,:3]).abs().mean(-1)
    return cost,good,photo,mask


def effect(left,right):
    c,g,p,m=left
    d,h,q,v=right
    if not torch.equal(v,m):raise ValueError('different support')
    delta=(c-d)*m
    color=(p-q)*m
    return torch.stack([(m&~g&h).sum(),(m&g&~h).sum(),delta.relu().sum(),(-delta).relu().sum(),
                        color.relu().sum(),(-color).relu().sum(),m.sum()]).double()


def losses(summary):
    # Corrections and regressions are both nonnegative. Never cancel before labelling.
    a,b,c,d,e,f,_=summary.unbind(-1)
    return torch.stack([a+4*c+.5*e,b+4*d+.5*f],-1)


def apply(model,x,props,acts,prior):
    rows=torch.arange(len(acts))
    bits=torch.nn.functional.one_hot((acts>=0).long(),4).float()
    s,idx,stats=write_ready(model,x,props[rows,acts.clamp_min(0)],bits,max_splits=0,compact=True)
    if not np.array_equal(idx.numpy(),np.arange(len(model.counts))) or stats['edited']!=int((acts>=0).sum()):
        raise ValueError('identity or quota changed')
    revoke=acts==0
    keys=x['ids'][revoke]
    if revoke.any():
        at=torch.cat([s.field.center[keys],s.field.rgb[keys]],1)
        if not torch.allclose(at,prior[revoke],atol=1e-6,rtol=1e-6):raise ValueError('stale undo')
        s.field.center[keys]=prior[revoke,:3]
        s.field.rgb[keys]=prior[revoke,3:]
        s.counts[keys.numpy()]-=1
        if s.counts[keys.numpy()].min()<1:raise ValueError('empty source')
    return s


def trajectory(start,later,panels):
    s=copy(start)
    results=[]
    for h,frame in enumerate(later,1):
        if h in panels:
            xy,v=panels[h]
            results.append(measure(image(packed(s.field),frame,xy,v),v))
        if h<len(later):s.update(frame)
    return results


@torch.no_grad()
def generate(scene,slot):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root=Path(os.environ['DATA'])
    digest,stream=frames(scene,root)
    jobs=read(root/'cache'/scene/'checked.csv')
    goals={int(r['index']):r for r in jobs[slot::4]}
    src=load(root/'sources'/(scene+'.pt'))
    state=SeedMap(max_additions=3072)
    order=list(stream)
    folder=root/'labels'/scene
    folder.mkdir(exist_ok=True,parents=True)
    for t,(i,frame) in enumerate(stream.items()):
        state.update(frame)
        if i not in goals:continue
        dest=folder/f'{i}.pt'
        if dest.exists():continue
        r=goals[i]
        x=load(root/'cache'/scene/f'{i:06}.pt')['sensor']
        if digest!=r['track_sha'] or not torch.equal(packed(state.field)[x['ids']],x['p']):
            raise ValueError('changed prefix')
        x,rev=revise(x,src[i],i,0.,TRAIN.index(scene)+1)
        f,props=packet(x,rev)
        rank=f['direct'].masked_fill(~f['valid'],-torch.inf).amax(1).argsort(descending=True,stable=True).numpy()
        rng=np.random.default_rng(270000*TRAIN.index(scene)+i)
        sites=np.r_[rng.choice(rank[:64],3,replace=False),rng.choice(rank[64:],3,replace=False)]
        future=order[t+1:t+9]
        later=[stream[j] for j in future]
        panels={h:(c,v) for h,_,c,v in panel(state,x,later)}
        ref=trajectory(state,later,panels)
        branches=[]
        for j in sites:
            for a in torch.where(f['valid'][j])[0].tolist():
                act=torch.full((len(rank),),-1,dtype=torch.long)
                act[j]=a
                this=apply(state,x,props,act,src[i]['prior'])
                fx=torch.stack([effect(u,v) for u,v in zip(ref,trajectory(this,later,panels),strict=True)])
                branches.append((int(j),int(x['ids'][j]),a,fx))
        atomic(dict(scene=scene,idx=i,track=digest,uid=r['ids_sha'],future=future,h=list(panels),
                    ids=x['ids'],sites=sites.tolist(),features=f,probes=branches),dest)
        print(scene,i,len(branches),len(future),flush=True)
    if not all((folder/f'{i}.pt').exists() for i in goals):raise ValueError('incomplete')


if __name__=='__main__':generate(sys.argv[1][:-2],int(sys.argv[1][-1]))
