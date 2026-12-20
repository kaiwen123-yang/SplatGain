"""Train-only extension. Cross candidate selection with the kind of subsequent operation."""
from pathlib import Path
import os,sys
import numpy as np
import torch
import cv2
from experiments.v3o_overlap import competitors,additional
from experiments.v3o_labels import (Origins,Ledger,SeedMap,frames,read,TRAIN,ingest,record,context,
    apply_plan,panel,trajectory,difference,next_update,atomic)
from experiments.v3m_labels import losses
from experiments.v3h_stream_report import publish


@torch.no_grad()
def run(s,part):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root=Path(os.environ['DATA'])
    stamp,stream=frames(s,root)
    rows=[int(q['index']) for q in read(root/f'cache/{s}/checked.csv')]
    check=set(rows[2::4])
    ids=set(rows[part::4])
    folder=root/'dense'/s
    folder.mkdir(parents=True,exist_ok=True)
    book,ledger=Origins(),Ledger()
    state=SeedMap(max_additions=3072)
    order=list(stream)
    for t,(i,frame) in enumerate(stream.items()):
        previous=state
        state=ingest(previous,frame)
        record(ledger,previous,state)
        book.record(previous,state,i)
        file=folder/f'{i}.pt'
        if i not in ids or file.exists():continue
        source=torch.load(root/f'labels/{s}/{i}.pt',weights_only=True)
        x,src,f,q,k,prior=context(ledger,book,previous,state,frame,stream[order[t-1]])
        assert source['track']==stamp and torch.equal(x['ids'],source['ids'])
        assert torch.equal(f['groups'],source['features']['groups'])
        frameset=[stream[v] for v in source['clock']]
        if len(frameset)<4:
            atomic([],file)
            continue
        v={h-2:(xy,V) for h,_,xy,V in panel(state,x,frameset) if h>2}
        plan=source['plan']
        free=(f['owner']>=0)&(plan[f['owner'].clamp_min(0)]<0)
        cache={}
        result=[]
        for j,a,weak,plain,_,_ in source['probes']:
            def rollout(choice,near,dense):
                action=plan.clone()
                action[j]=choice
                branch=apply_plan(state,x,f,q,k,action,prior)
                for moment in frameset[:2]:branch=ingest(branch,moment)
                def evaluate(candidate):return trajectory(candidate,frameset[2:],v)
                mix,count=additional(branch,dense,frameset[1],frameset[0])
                ans={'dense_mixed':evaluate(mix)}
                if i in check:
                    ans['near_mixed']=evaluate(additional(branch,near,frameset[1],frameset[0])[0])
                    moved=next_update(branch,dense,frameset[1])[0] if len(dense) else branch
                    ans['dense_refit']=evaluate(moved)
                return ans,count
            if j not in cache:
                group=f['groups'][j]
                center=x['p'][group[group>=0],:3].mean(0)
                distance=(x['p'][:,:3]-center).norm(dim=1)
                fixed=torch.where(free)[0]
                near=x['ids'][fixed[distance[fixed].argsort()[:32]]]
                dense=competitors(state,x,f,j,frameset[1])
                before,base=rollout(-1,near,dense)
                cache[j]=(near,dense,before,base)
            near,dense,before,base=cache[j]
            current,n=rollout(a,near,dense)
            d={tag:difference(before[tag],current[tag]) for tag in current}
            result.append((j,a,d,len(dense),base,n))
        atomic(result,file)
        print(s,i,len(result),i in check,flush=True)
    if not all((folder/f'{k}.pt').is_file() for k in ids):raise ValueError('missing labels')


def collect():
    root=Path(os.environ['DATA'])
    detail=[]
    for s in TRAIN:
        for p in sorted((root/'dense'/s).glob('*.pt')):
            pairs=torch.load(p,weights_only=True)
            if not pairs:continue
            original=torch.load(root/'labels'/s/p.name,weights_only=True)
            cross=len(pairs[0][2])==3
            for pack,old in zip(pairs,original['probes'],strict=True):
                j,a,delta,available,w0,w1=pack
                assert (j,a)==old[:2]
                delta['near_refit']=old[2][2:]
                for name,outcome in delta.items():
                    def signed(u):
                        t=losses(u)
                        return t[:,0]-t[:,1]
                    orig=signed(old[3][2:])
                    live=signed(outcome)
                    for h,x,y in zip(original['h'][2:],orig.tolist(),live.tolist(),strict=True):
                        detail.append(dict(scene=s,h=h,method=name,cross=int(cross),different=int(abs(x-y)>1e-5),
                            reverse=int(x*y<-1e-8),diff=abs(x-y)))
    values=[]
    for name in ('near_refit','dense_refit','near_mixed','dense_mixed'):
        for key,control in [('cross',True),('full',False)]:
            rows=[r for r in detail if r['method']==name and (not control or r['cross'])]
            if not control and name in ('near_mixed','dense_refit'):continue
            values.append(dict(method=name,subset=key,tests=len(rows),changed=sum(r['different'] for r in rows),
                          reversal=sum(r['reverse'] for r in rows),mean_abs=np.mean([r['diff'] for r in rows])))
    print(values,flush=True)
    publish(Path('results/v3o'),'crossed',values)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:run(sys.argv[1][:-2],int(sys.argv[1][-1]))
