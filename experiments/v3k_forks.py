"""Train-only causal forks: write once, reassociate ordinary RGB-D for eight steps, measure before fusion."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
import csv
from hashlib import sha256
import cv2
import numpy as np
import torch
from experiments.v3h_learn_pair_render import image
from experiments.v3h_learn_train import atomic
from splatgain.v3_learn_data import TRAIN,packed,project,visibility,write_ready
from splatgain.v3b_learn import cost,support
from splatgain.v3j_learn import prepare,BUDGET
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.v3.tum import K


def frames(scene,base):
    with np.load(base/'frames'/(scene+'.npz')) as d:
        if scene not in TRAIN or str(d['scene'])!=scene:
            raise ValueError('training split')
        k=K.copy()
        k[:2,2]-=1
        k[:2]/=4
        return str(d['track']),{int(i):Frame(str(i),float(t),k,T,r.astype('f')/255.,z.astype('f')/5000.)
            for i,t,T,r,z in zip(d['ids'],d['times'],d['poses'],d['rgb'],d['depth'],strict=True)}


def intervene(model,x,props,action,prior):
    ids=x['ids']
    keep=action>=0
    if int(keep.sum())!=BUDGET:
        raise ValueError('budget')
    pts=props[torch.arange(len(ids)),action.clamp_min(0)]
    bits=torch.nn.functional.one_hot(keep.long(),4).float()
    state,gather,stats=write_ready(model,x,pts,bits,max_splits=0,compact=True)
    if not np.array_equal(gather.numpy(),np.arange(len(model.counts))) or stats['edited']!=BUDGET:
        raise ValueError('identity changed')
    revoked=action==0
    ix=ids[revoked]
    value=torch.cat([state.field.center[ix],state.field.rgb[ix]],1)
    if not torch.allclose(value,prior[revoked],atol=1.e-6,rtol=1.e-6):
        raise ValueError('invalid rollback')
    state.field.center[ix]=prior[revoked,:3]
    state.field.rgb[ix]=prior[revoked,3:]
    state.counts[ix.numpy()]-=1
    if (state.counts<1).any():raise ValueError('no remaining support')
    return state


def panel(model,x,later,horizons=(1,2,4,8)):
    original=packed(model.field)
    return [(k,frame,project(original,frame)[0][x['ids'].numpy()],visibility(original,x['ids'].numpy(),frame))
            for k,frame in enumerate(later,1) if k in horizons]


def rollout(model,views,later,ids):
    """Pixels remain tied to the pre-action diagram. Each branch gets its own subsequent matches."""
    state=copy(model)
    costs=[]
    counts=[]
    detail=[]
    at={j:(centers,v) for j,_,centers,v in views}
    for j,frame in enumerate(later,1):
        if j in at:
            centers,v=at[j]
            img=image(packed(state.field),frame,centers,v)
            costs.append(cost(img,v))
            mask=v['inside'].bool()&(v['obs'][...,3]>.12)
            vis=mask&(img[...,4]>.01)
            e=(img[...,3]/img[...,4].clamp_min(1.e-4)-v['obs'][...,3]).abs()
            err=(img[...,:3]+.05*(1-img[...,4:])-v['obs'][...,:3])
            detail.append([j,int(mask.sum()),int(vis.sum()),float(e[vis].double().sum()),
                           int((vis&(e<=.1)).sum()),float(err[mask].double().square().sum())])
        if j<len(later):
            before=state.counts[ids].copy()
            state.update(frame)
            counts.append(state.counts[ids]-before)
    return torch.stack(costs),np.array(counts),detail


def load(p):
    return torch.load(p,weights_only=True,map_location='cpu')


@torch.no_grad()
def generate(scene,slot,stride,base):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    path=base/'cache'/scene
    out=base/'forks'/scene
    out.mkdir(parents=True,exist_ok=True)
    with (path/'checked.csv').open() as f:
        rows=list(csv.DictReader(f))
    digest,stream=frames(scene,base)
    sources=load(base/'sources'/(scene+'.pt'))
    if len(rows)!=96 or any(digest!=r['track_sha'] for r in rows):
        raise ValueError('wrong camera history')
    requested={int(r['index']):r for r in rows[slot::stride]}
    model=SeedMap(max_additions=3072)
    order=list(stream)
    total=0
    for t,(i,frame) in enumerate(stream.items()):
        model.update(frame)
        if i not in requested:continue
        final=out/f'{i}.pt'
        if final.exists():
            total+=1
            continue
        x=load(path/f'{i:06}.pt')['sensor']
        y=sources[i]
        ids=x['ids'].numpy()
        if (not torch.equal(packed(model.field)[ids],x['p']) or not np.array_equal(model.counts[ids],y['count'].numpy())
                or not np.array_equal(y['ids'].numpy(),ids) or not np.allclose(frame.pose,x['cur']['T'].numpy())):
            raise ValueError(f'prefix mismatch {i}')
        ok=y['count']>1
        rev=torch.zeros(len(ids),12)
        rev[:,3:9]=(y['prior']-torch.cat([x['p'][:,:3],x['p'][:,16:]],1))*ok[:,None]
        rev[:,9]=ok
        rev[:,11]=ok/y['count'].float()
        features,props=prepare(x,rev)
        rng=np.random.default_rng(i+110000*TRAIN.index(scene))
        sites=np.sort(rng.choice(len(ids),BUDGET,replace=False))
        # Every chosen site sees all its legal actions, in shuffled order across four branches.
        choices=torch.full((4,len(ids)),-1,dtype=torch.long)
        for j in sites:
            valid=torch.where(features['valid'][j])[0].tolist()
            choices[:,j]=torch.tensor(np.resize(rng.permutation(valid),4))
        if not features['valid'][sites,choices[:,sites]].all():
            raise ValueError('illegal intervention')
        future=order[t+1:t+9]
        later=[stream[k] for k in future]
        if not later or min(future)<=i:raise ValueError('bad clock')
        views=panel(model,x,later)
        seen=torch.stack([support(v) for j,f,c,v in views])
        base_y,matches,_=rollout(model,views,later,ids)
        costs=[]
        changed=0
        for choice in choices:
            alt=intervene(model,x,props,choice,y['prior'])
            value,updated,_=rollout(alt,views,later,ids)
            costs.append(value)
            changed+=int((updated!=matches).sum())
        mat=torch.stack(costs)
        if not torch.isfinite(mat).all():raise ValueError('nonfinite counterfactual')
        atomic(dict(scene=scene,index=i,source=digest,features=features,sites=torch.from_numpy(sites),
                    choices=choices,base=base_y,cost=mat,seen=seen,changed=changed,
                    horizons=[v[0] for v in views],future=future,uid=requested[i]['ids_sha']),final)
        total+=1
        print(scene,i,total,len(future),changed,flush=True)
    if total!=len(requested):raise ValueError('missing prefix')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=TRAIN)
    p.add_argument('slot',type=int)
    p.add_argument('--stride',type=int,default=2)
    p.add_argument('--base',type=Path,default=Path('.'))
    generate(**vars(p.parse_args()))
