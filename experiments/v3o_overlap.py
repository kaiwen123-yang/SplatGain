"""Post-fit stress test: competing old UIDs on the same rays, outside the original 204."""
from pathlib import Path
import sys,os
import numpy as np
import torch,cv2
from scipy.spatial import cKDTree
from experiments.v3o_labels import (context,apply_plan,record,ingest,Origins,Ledger,SeedMap,frames,
                                     panel,trajectory,difference,read,packed,TRAIN)
from experiments.v3h_stream_report import publish
from experiments.v3m_labels import losses
from splatgain.v3_learn_data import project,visibility,write_ready
from splatgain.v3j_learn import alternatives,view_effect


def competitors(state,x,f,j,frame):
    p=packed(state.field)
    uv,z=project(p,frame)
    eligible=(z>.3)&(z<8.)&(uv[:,0]>=0)&(uv[:,0]<160)&(uv[:,1]>=0)&(uv[:,1]<120)
    eligible[x['ids'].numpy()]=False
    others=np.flatnonzero(eligible)
    if not len(others):return torch.zeros(0,dtype=torch.long)
    group=x['ids'][f['owner']==j].numpy()
    d,c=cKDTree(uv[others]).query(uv[group],k=min(48,len(others)))
    c=others[np.asarray(c).reshape(len(group),-1)]
    dist=np.asarray(d).reshape(c.shape)
    # Same projected footprint, with an explicit depth-consistency filter.
    gap=abs(z[c]-z[group,None])
    pos=(dist<=3.)&(gap<.15)
    score=dist+.4*gap/.05
    ids=c[pos][np.argsort(score[pos],kind='stable')]
    keep=list(dict.fromkeys(ids.tolist()))[:32]
    if not set(keep).isdisjoint(x['ids'].tolist()):raise ValueError('overlap with current write')
    return torch.tensor(keep,dtype=torch.long)


def additional(state,ids,cur,prev):
    if not len(ids):return state,0
    p=packed(state.field)
    packet=dict(ids=ids,p=p[ids],meta=torch.zeros(len(ids),3),cur=visibility(p,ids.numpy(),cur),
                old=visibility(p,ids.numpy(),prev))
    cand,valid=alternatives(packet,torch.zeros(len(ids),12))
    a=view_effect(p[ids],cand,packet['cur'])[0]
    b=view_effect(p[ids],cand,packet['old'])[0]
    score,idx=(a+.5*b).masked_fill(~valid,-torch.inf).max(1)
    bits=torch.nn.functional.one_hot((score>0.).long(),4).float()
    result,_,stats=write_ready(state,packet,cand[torch.arange(len(ids)),idx],bits,max_splits=0,compact=True)
    return result,stats['edited']


@torch.no_grad()
def run(s,part):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root=Path(os.environ['DATA'])
    stamp,stream=frames(s,root)
    goals=[int(q['index']) for q in read(root/f'cache/{s}/checked.csv')[2::4]][part::2]
    seq=list(stream)
    state=SeedMap(max_additions=3072)
    book,ledger=Origins(),Ledger()
    results=[]
    for t,(i,fr) in enumerate(stream.items()):
        prev=state
        state=ingest(prev,fr)
        record(ledger,prev,state)
        book.record(prev,state,i)
        if i not in goals:continue
        trial=torch.load(root/f'labels/{s}/{i}.pt',weights_only=True)
        x,src,f,table,kinds,prior=context(ledger,book,prev,state,fr,stream[seq[t-1]])
        assert torch.equal(x['ids'],trial['ids']) and torch.equal(f['owner'],trial['features']['owner'])
        future=[stream[k] for k in trial['clock']]
        if len(future)<4:continue
        h={k-2:(u,v) for k,_,u,v in panel(state,x,future) if k>2}
        cache={}
        for j,a,weak,passive,_,_ in trial['probes']:
            if j not in cache:
                candidates=competitors(state,x,f,j,future[1])
                def branch(action):
                    plan=trial['plan'].clone()
                    plan[j]=action
                    after=apply_plan(state,x,f,table,kinds,plan,prior)
                    for fr2 in future[:2]:after=ingest(after,fr2)
                    edited,w=additional(after,candidates,future[1],future[0])
                    return trajectory(edited,future[2:],h),w
                base,bw=branch(-1)
                cache[j]=base,bw
            assert j in cache and cache[j][1]==bw
            new,extra=branch(a)
            live=difference(base,new)
            for p,(offset,delta) in enumerate(zip(h,live,strict=True)):
                def net(x):
                    L=losses(x)
                    return float(L[0]-L[1])
                z=net(passive[p+2])
                y=net(weak[p+2])
                q=net(delta)
                results.append(dict(scene=s,h=offset+2,prefix=goals.index(i),eligible=len(candidates),
                         base_writes=bw,edited_writes=extra,original=z,sparse=y,dense=q))
        print(s,i,len(results),flush=True)
    publish(root/'output',f'overlap_{s}_{part}',results)


def collect():
    root=Path(os.environ['DATA'])/'output'
    rows=[]
    for s in TRAIN:
        source=sum([read(root/f'overlap_{s}_{i}.csv') for i in [0,1]],[])
        for h in [4,8]:
            r=[v for v in source if int(v['h'])==h]
            def col(k):return np.array([float(x[k]) for x in r])
            z,y,q=map(col,['original','sparse','dense'])
            rows.append(dict(scene=s,h=h,tests=len(r),eligible=int((col('eligible')>0).sum()),
                        edited=int((col('edited_writes')>0).sum()),sparse_change=int((abs(y-z)>1.e-5).sum()),
                        dense_change=int((abs(q-z)>1.e-5).sum()),sparse_flip=int((z*y<-1.e-8).sum()),
                        dense_flip=int((q*z<-1.e-8).sum()),sparse_mean=abs(y-z).mean(),dense_mean=abs(q-z).mean()))
    publish(Path('results/v3o'),'overlap',rows)
    print({k:sum(r[k] for r in rows) for k in list(rows[0])[2:-2]},flush=True)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1][:-2],int(sys.argv[1][-1]))
