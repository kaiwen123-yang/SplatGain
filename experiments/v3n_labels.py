"""Factorial sensor intervention. Never read held queries while fitting the group policy."""
import os,sys
from pathlib import Path
import numpy as np
import torch
import cv2
from experiments.v3m_stream import ingest,record,Ledger
from experiments.v3m_labels import apply,trajectory,panel,effect,losses,frames,read,atomic
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import TRAIN,packed
from splatgain.v3n_surface import Origins,choose
from splatgain.v3n_joint import prepare,materialize


def intervene(state,x,table,choices,prior,side=None):
    pts,kinds=materialize(table,choices)
    if side is not None:kinds[1-side::2]=-1
    return apply(state,x,pts[:,None].expand(-1,5,-1),kinds,prior)


def context(ledger,book,prev,state,fr,old):
    x,src,geo=choose(prev,state,fr,old,book)
    rev=ledger.revisions(state,np.arange(len(state.counts)),x)
    f,table=prepare(packed(state.field),x,rev,src,geo)
    return x,src,geo,f,table,ledger.store[x['ids'],:6]


@torch.no_grad()
def run(s,slot):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    root=Path(os.environ['DATA'])
    if s not in TRAIN:raise ValueError('train only')
    stamp,stream=frames(s,root)
    targets=read(root/'cache'/s/'checked.csv')[slot::4]
    if not all(r['track_sha']==stamp for r in targets):raise ValueError('clock')
    goal={int(r['index']) for r in targets}
    out=root/'labels'/s
    out.mkdir(parents=True,exist_ok=True)
    seq=list(stream)
    state=SeedMap(max_additions=3072)
    book,ledger=Origins(),Ledger()
    for t,(i,fr) in enumerate(stream.items()):
        prev=state
        state=ingest(prev,fr)
        record(ledger,prev,state)
        book.record(prev,state,i)
        dest=out/f'{i}.pt'
        if i not in goal or dest.exists():continue
        if t<1:raise ValueError('missing history')
        x,src,geo,f,table,prior=context(ledger,book,prev,state,fr,stream[seq[t-1]])
        valid=f['valid']
        value=f['score'].masked_fill(~valid,-torch.inf).amax(1)
        ids=value.argsort(stable=True,descending=True)[:int(valid.any(1).sum())].numpy()
        if len(ids)<32:raise ValueError('insufficient patch budget')
        rng=np.random.default_rng(92000*TRAIN.index(s)+i)
        sites=rng.choice(ids[:32],2,replace=False).tolist()+[int(rng.choice(ids[32:] if len(ids)>32 else ids[:32]))]
        future=seq[t+1:t+9]
        later=[stream[a] for a in future]
        planes={h:(u,v) for h,_,u,v in panel(state,x,later)}
        base=trajectory(state,later,planes)
        probes=[]
        for j in sites:
            actions=f['score'][j].masked_fill(~valid[j],-torch.inf).argsort(descending=True,stable=True)[:int(valid[j].sum())].tolist()
            for a in [actions[0],int(rng.choice(actions[1:]))]:
                choices=torch.full((len(valid),),-1,dtype=torch.long)
                choices[j]=a
                delta=[]
                for side in (0,1,None):
                    candidate=intervene(state,x,table,choices,prior,side)
                    result=trajectory(candidate,later,planes)
                    delta.append(torch.stack([effect(u,v) for u,v in zip(base,result,strict=True)]))
                probes.append((j,a,torch.stack(delta)))
        atomic(dict(scene=s,index=i,track=stamp,ids=x['ids'],sources=torch.tensor(src),features=f,
                    clock=future,h=list(planes),probes=probes),dest)
        print(s,i,len(ids),len(probes),len(future),flush=True)
    if any(not (out/f'{i}.pt').exists() for i in goal):raise ValueError('incomplete')


if __name__=='__main__':run(sys.argv[1][:-2],int(sys.argv[1][-1]))
