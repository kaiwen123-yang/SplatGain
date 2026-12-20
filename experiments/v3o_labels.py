"""Counterfactual value after a joint write, reassociation, and a second contextual write."""
from pathlib import Path
import os,sys
import numpy as np
import cv2
import torch
from experiments.v3n_stream import TRAIN,SeedMap,record,ingest,Ledger,Origins,read
from experiments.v3n_labels import panel,frames,atomic,effect,trajectory
from experiments.v3h_learn_pair_render import image
from experiments.v3m_labels import apply,measure
from splatgain.v3_learn_data import packed,visibility,write_ready
from splatgain.v3n_surface import choose
from splatgain.v3o_groups import prepare,decide,materialize
from splatgain.v3j_learn import refit


def context(ledger,book,before,state,fr,prev,single=False):
    x,src,_=choose(before,state,fr,prev,book)
    rev=ledger.revisions(state,np.arange(len(state.counts)),x)
    f,q,k=prepare(packed(state.field),x,rev,src,single)
    return x,src,f,q,k,ledger.store[x['ids'],:6]


def apply_plan(state,x,f,table,kinds,choice,prior):
    pts,codes=materialize(f,table,kinds,choice)
    return apply(state,x,pts[:,None].expand(-1,5,-1),codes,prior)


def next_update(state,ids,frame):
    # An identical later request for both branches, using their own updated state.
    field=packed(state.field)
    v=visibility(field,ids.numpy(),frame)
    p=field[ids]
    a,w=refit(p,v)
    q=p.clone()
    q[:,:3]+=a[:,:3]/(1.+w)
    q[:,16:]+=a[:,3:]/(1.+w)
    # Unsupported rays do not get fabricated edits.
    use=(q!=p).any(1)
    bits=torch.nn.functional.one_hot(use.long(),4).float()
    out,idx,stats=write_ready(state,dict(ids=ids,p=p,meta=p.new_zeros(len(ids),3)),q,bits,max_splits=0,compact=True)
    if not np.array_equal(idx.numpy(),np.arange(len(state.counts))):raise ValueError('UID lost')
    return out,stats['edited']


def rollout(start,later,views,ids):
    s=start
    common=[]
    limit=min(2,len(later))
    for k,fr in enumerate(later[:limit],1):
        uv,v=views[k]
        common.append(measure(image(packed(s.field),fr,uv,v),v))
        if k<len(later):s=ingest(s,fr)
    if len(later)<4:return common,common,0
    second,count=next_update(s,ids,later[1])
    rest={j-2:value for j,value in views.items() if j>2}
    return (common+trajectory(second,later[2:],rest),common+trajectory(s,later[2:],rest),count)


def difference(a,b):
    return torch.stack([effect(u,v) for u,v in zip(a,b,strict=True)])


@torch.no_grad()
def run(s,slot):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    root=Path(os.environ['DATA'])
    if s not in TRAIN:raise ValueError('training split')
    stamp,stream=frames(s,root)
    items=read(root/f'cache/{s}/checked.csv')[slot::4]
    if not all(r['track_sha']==stamp for r in items):raise ValueError('changed poses')
    ids={int(r['index']) for r in items}
    dest=root/'labels'/s
    dest.mkdir(parents=True,exist_ok=True)
    book,ledger=Origins(),Ledger()
    state=SeedMap(max_additions=3072)
    order=list(stream)
    for pos,(i,fr) in enumerate(stream.items()):
        before=state
        state=ingest(before,fr)
        record(ledger,before,state)
        book.record(before,state,i)
        where=dest/f'{i}.pt'
        if i not in ids or where.exists():continue
        x,src,f,table,kinds,prior=context(ledger,book,before,state,fr,stream[order[pos-1]])
        plan=decide(f,f['direct'])
        rng=np.random.default_rng(73169*TRAIN.index(s)+i)
        active=torch.where(plan>=0)[0].numpy()
        weights=f['weight'][active].numpy()
        sites=rng.choice(active,size=3,replace=False,p=weights/weights.sum())
        unused=(f['owner']>=0)&(plan[f['owner'].clamp_min(0)]<0)
        future=order[pos+1:pos+9]
        later=[stream[j] for j in future]
        views={h:(c,v) for h,_,c,v in panel(state,x,later)}
        probes=[]
        for j in sites:
            group=f['groups'][j]
            center=x['p'][group[group>=0],:3].mean(0)
            distance=(x['p'][:,:3]-center).norm(dim=1)
            fixed=torch.where(unused)[0]
            other=x['ids'][fixed[distance[fixed].argsort()[:32]]]
            if len(other)!=32 or not set(other.tolist()).isdisjoint(x['ids'][group[group>=0]].tolist()):
                raise ValueError('wrong downstream request')
            def branch(act):
                opts=plan.clone()
                opts[j]=act
                return rollout(apply_plan(state,x,f,table,kinds,opts,prior),later,views,other)
            ref,ordinary,base_writes=branch(-1)
            a=int(plan[j])
            allowed=torch.where(f['valid'][j])[0].tolist()
            allowed.remove(a)
            for choice in (a,int(rng.choice(allowed))):
                active,baseline,written=branch(choice)
                probes.append((int(j),choice,difference(ref,active),difference(ordinary,baseline),base_writes,written))
        if sum(f['weight'][plan>=0])!=32:raise ValueError('unequal original edit')
        atomic(dict(scene=s,index=i,clock=future,track=stamp,h=list(views),features=f,probes=probes,
                    ids=x['ids'],sources=torch.as_tensor(src),plan=plan),where)
        print(s,i,len(probes),int(f['weight'].max()),len(later),flush=True)
    if any(not (dest/f'{i}.pt').is_file() for i in ids):raise ValueError('missing prefix')


if __name__=='__main__':run(sys.argv[1][:-2],int(sys.argv[1][-1]))
