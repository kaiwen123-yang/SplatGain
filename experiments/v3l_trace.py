"""Trace one actual action replacement, retaining the other 63 edits verbatim."""
from pathlib import Path
import numpy as np
import torch
import cv2
from scipy.spatial import cKDTree
from dataclasses import dataclass
from argparse import ArgumentParser
from copy import copy
from experiments.v3k_forks import frames,load,intervene,panel
from experiments.v3h_learn_train import atomic
from experiments.v3i_learn_train import revise
from experiments.v3h_stream_report import read,publish
from splatgain.v3_learn_data import packed,TRAIN,project
from splatgain.v3j_learn import prepare
from splatgain.v3k_learn import combine
from splatgain.v3b_learn import cost,support
from splatgain.v3_learn import raster
from splatgain.seedmap import SeedMap


def birth_uid(step,pixels):
    """Positive IDs are shared prefix rows. Later births use the actual clock and source pixel."""
    return -1-(np.int64(step)<<32)-np.asarray(pixels,dtype='i8')


def advance(state,uid,frame,step):
    # State.update recomputes projective matches, averaging and the actual birth subset.
    record=[]
    state.update(frame,association=lambda old,px,add:record.append((old,px,add)))
    (old,px,add),=record
    owner=np.full(frame.depth.size,np.iinfo('i8').min,dtype='i8')
    owner[px]=uid[old]
    newborn=birth_uid(step,add)
    owner[add]=newborn
    return np.r_[uid,newborn],owner


def witness(state,uid,frame,centers,v):
    # Same 16-neighbour raster and robust cost as v3k, with ordered IDs and visibility.
    p=packed(state.field)
    uv,z=project(p,frame)
    h,w=frame.size
    ok=(z>.05)&(uv[:,0]>-8)&(uv[:,0]<w+8)&(uv[:,1]>-8)&(uv[:,1]<h+8)
    ids=np.flatnonzero(ok)
    if len(ids)<16:raise ValueError('too few supported candidates')
    idx=ids[cKDTree(uv[ids]).query(centers,k=16)[1]]
    idx=np.take_along_axis(idx,np.lexsort((idx,z[idx]),axis=1),1)
    stack=raster(p[idx.ravel()],dict(v,uv=v['uv'].repeat_interleave(16,0))).view(len(idx),16,4,5)
    trans=torch.cumprod(1.-stack[...,4:],1)
    contributions=torch.cat([stack[:,:1],stack[:,1:]*trans[:,:-1]],1)
    im=contributions.sum(1)
    visible=contributions[...,4]
    ranks=visible.argmax(1).numpy()
    owner=np.take_along_axis(uid[idx],ranks,axis=1)
    owner[visible.max(1).values.numpy()<.01]=np.iinfo('i8').min
    return cost(im,v).numpy(),uid[idx],owner,(visible>.01).numpy(),im.numpy()


def unfold(start,views,stream):
    s=copy(start)
    ids=np.arange(len(s.counts),dtype='i8')
    obs={h:(c,v) for h,_,c,v in views}
    history=[]
    for k,(index,frame) in enumerate(stream,1):
        w=witness(s,ids,frame,*obs[k]) if k in obs else None
        association=None
        if k!=len(stream):
            ids,association=advance(s,ids,frame,index)
        history.append((w,association))
    return history


def changes(before,after,focal,x,views):
    """Track UID transitions, co-compositing, visibility flips and downstream reassociation."""
    active={int(x['ids'][focal])}
    stats=[]
    gain=[]
    for h,(left,right) in enumerate(zip(before,after,strict=True),1):
        A,B=left[0],right[0]
        if A is not None:
            v=views[h]
            valid=(v['inside'].numpy().astype(bool)&(v['obs'][...,3].numpy()>.12))
            ok=valid.any(1)
            ids=np.array(sorted(active),'i8')
            reached=np.zeros(len(ok),bool)
            for q in (A,B):
                member=np.isin(q[1],ids)
                reached|=(member[:,:,None]&q[3]&valid[:,None,:]).any((1,2))
            front=((A[2]!=B[2])&valid).any(1)
            # A depth-order change requires two common contributors that have reversed order.
            order=(A[1]!=B[1]).any(1)&ok
            reversed_order=np.zeros(len(ok),bool)
            for j in np.flatnonzero(order):
                seen_a=A[1][j][(A[3][j]&valid[j]).any(1)]
                seen_b=B[1][j][(B[3][j]&valid[j]).any(1)]
                seq={u:t for t,u in enumerate(seen_a)}
                common=[seq[u] for u in seen_b if u in seq]
                reversed_order[j]=any(a>b for a,b in zip(common,common[1:]))
            raw=(A[0]-B[0])*ok
            # Include all changed measured stencils, even when causal tracing misses the path.
            other=np.arange(len(raw))!=focal
            denom=max(1,int(ok.sum()))
            gain.append([h,raw.sum(),raw[focal],np.abs(raw).sum(),np.abs(raw[other]).sum(),
                         np.abs(raw[reached|front|reversed_order]).sum(),denom])
            stats.append(dict(h=h,active=len(active),reached=int(reached.sum()),occlusion=int(front.sum()),
                reorder=int(reversed_order.sum()),pairs_changed=int(order.sum()),stencils=int(ok.sum()),
                nonzero=int((abs(raw)>1.e-5).sum()),rematched=0,birth_changes=0))
        if left[1] is not None:
            a,b=left[1],right[1]
            different=a!=b
            if different.any():
                aa,bb=a[different],b[different]
                sentinel=np.iinfo('i8').min
                # Changed owners are actual effects of this single replacement, including displaced births.
                active.update(int(k) for k in np.unique(np.r_[aa,bb]) if k!=sentinel)
                stats[-1]['rematched']+=int(((aa>=0)|(bb>=0)).sum())
                stats[-1]['birth_changes']+=int(((aa<0)&(aa!=sentinel)|(bb<0)&(bb!=sentinel)).sum())
    return np.array(gain,dtype='d'),stats


def alternatives(f,x,seed):
    direct=combine(f,x,None,'direct')['act']-1
    rng=np.random.default_rng(seed)
    choices=[]
    selected=direct.numpy()>=0
    # Spread legal alternatives over source restores, footprint changes and refits.
    for j in [0,3,1,2,0,3]:
        available=selected&f['valid'][:,j].numpy()&(direct.numpy()!=j)
        for k,_ in choices:available[k]=False
        if not available.any():continue
        pick=int(rng.choice(np.flatnonzero(available)))
        choices.append((pick,j))
    return direct,choices


@torch.no_grad()
def generate(root,scene,slot):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if scene not in TRAIN:raise ValueError('no development data for training')
    digest,stream=frames(scene,root)
    order=list(stream)
    archive=load(root/'sources'/(scene+'.pt'))
    folder=root/'cache'/scene
    goal={int(r['index']):r for r in read(folder/'checked.csv')[slot::2]}
    dest=root/'trace'/scene
    dest.mkdir(exist_ok=True,parents=True)
    model=SeedMap(max_additions=3072)
    done=0
    for t,(idx,frame) in enumerate(stream.items()):
        model.update(frame)
        if idx not in goal:continue
        entry=goal[idx]
        final=dest/f'{idx}.pt'
        if final.exists():
            done+=1
            continue
        x=load(folder/f'{idx:06}.pt')['sensor']
        src=archive[idx]
        if (digest!=entry['track_sha'] or not torch.equal(packed(model.field)[x['ids']],x['p']) or
            not torch.equal(x['ids'],src['ids'])):raise ValueError('changed anchor')
        x,rev=revise(x,src,idx,0.,TRAIN.index(scene)+1)
        f,p=prepare(x,rev)
        direct,choices=alternatives(f,p,idx+13)
        future=[(i,stream[i]) for i in order[t+1:t+9]]
        v=panel(model,x,[fr for _,fr in future])
        views={k:a for k,_,_,a in v}
        base=unfold(intervene(model,x,p,direct,src['prior']),v,future)
        branches=[]
        for k,a in choices:
            arms=direct.clone()
            arms[k]=a
            if int((arms>=0).sum())!=64 or int((arms!=direct).sum())!=1:
                raise ValueError('not a single action')
            state=intervene(model,x,p,arms,src['prior'])
            delta,stats=changes(base,unfold(state,v,future),k,x,views)
            branches.append(dict(index=k,uid=int(x['ids'][k]),current=int(direct[k]),other=a,
                delta=torch.tensor(delta),events=stats))
        atomic(dict(scene=scene,index=idx,uid=entry['ids_sha'],future=[i for i,_ in future],
            base=direct,branches=branches),final)
        done+=1
        print(scene,idx,done,len(choices),flush=True)
    if done!=len(goal):raise ValueError('missing history')


if __name__=='__main__':
    args=ArgumentParser(description=__doc__)
    args.add_argument('scene',choices=TRAIN)
    args.add_argument('slot',type=int,choices=(0,1))
    args.add_argument('--root',type=Path,default=Path('.'))
    generate(**vars(args.parse_args()))
