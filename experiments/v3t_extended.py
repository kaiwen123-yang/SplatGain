"""Frozen decision extension, matched 32-step support. No additional optimization or refitting."""
from pathlib import Path
import torch,cv2
import numpy as np
import sys
from statistics import mean
from experiments.v3t_forks import (DATA,TRAIN,SPEC,BANK,SCENES,PUB,NAMES,read,publish,sequence,SeedMap,
                        packed,visibility,options,panel,fit,camera,observe,apply,accepted,request,
                        ingest,additional,render_dense,region_delta,cached,charge,signature)
OUT=DATA/'output'
STEPS=(4,8,16,32)

def extended(state,p,out,later,others):
    working=apply(state,p.x,out)
    first=camera(later[0],out['delta'])
    result={}
    for h,fr in enumerate(later,1):
        if h in STEPS:result[h]=render_dense(working,fr)
        if h==len(later):break
        working=ingest(working,first if h==1 else fr)
        if h==2:working,_=additional(working,others,fr,first)
    return result

@torch.inference_mode()
def run(s):
    dest=OUT/f'extend_{s}.csv'
    if dest.exists():return
    stamp,frames=sequence(s)
    instances=list(frames)
    manifest={int(r['index']):r for r in read(SPEC) if r['role']=='diagnostic' and r['scene']==s}
    state=SeedMap(max_additions=3072)
    rows=[]
    assert len(manifest)==8
    for t,(index,now) in enumerate(frames.items()):
        state.update(now)
        if index not in manifest:continue
        rec=manifest[index]
        assert rec['state']==state.fingerprint and rec['track']==stamp
        raw=torch.load(DATA/f'prefix/{s}/{index}.pt',weights_only=True,map_location='cpu')
        stored=torch.load(BANK/f'{s}/{index}.pt',weights_only=True,map_location='cpu')
        assert stored['source']==signature() and raw['later']==instances[t+1:t+9]
        p=cached(s,index,raw)
        field=packed(state.field)
        mid=frames[instances[t+1]]
        w=visibility(field,p.x['ids'].numpy(),mid)
        guard=panel(field,p,mid,w)
        plans,params,q,eligible,cue=options(p,now,mid,w)
        assert torch.equal(plans,stored['plan']) and torch.equal(eligible,stored['eligible'])
        last=max(h for h in STEPS if t+h<len(instances))
        future=[frames[k] for k in instances[t+1:t+last+1]]
        others=request(state,p.x,future[1])
        reference=None
        for j,a in enumerate(NAMES):
            plan,par=plans[j],params[j]
            first=fit(p,'ddd',plan,par,guard)
            obs=observe(state,apply(state,p.x,first),p.x,camera(mid,first['delta']),future[1])
            keep=accepted(p,'ddd',None,plan,obs)
            assert charge(keep)==48 and torch.equal(keep,stored['keep'][j])
            out=fit(p,'ddd',keep,par,guard)
            assert torch.allclose(out['pose'],stored['delta'][j],atol=1.e-6)
            values=extended(state,p,out,future,others)
            if not j:reference=values
            for h in values:
                z=region_delta(reference[h],values[h])
                if h<=8:
                    # Floating depth interpolation is not a threshold count.
                    prior=stored['labels'][j,STEPS.index(h)]
                    assert torch.equal(z[:,[0,1,3,4]],prior[:,[0,1,3,4]])
                rows.append(dict(scene=s,index=index,branch=a,h=h,last=last,valid=int(z[:,3].sum()),
                         edge=int(z[0,3]),edge_fix=int(z[0,0]),edge_harm=int(z[0,1]),fixed=int(z[:,0].sum()),
                         damaged=int(z[:,1].sum()),gain_m=float(z[:,2].sum())))
        print(s,index,last,len(rows),flush=True)
    publish(OUT,f'extend_{s}',rows)

def collect():
    rows=sum([read(OUT/f'extend_{s}.csv') for s in SCENES],[])
    bank={(r['scene'],r['index'],r['branch'],int(r['h'])):r for r in rows}
    assert len(rows)==len(bank) and len([v for v in rows if int(v['h'])<=8])==896
    choices=read(PUB/'diagnostic.csv')
    out=[]
    for split in ('dev','training'):
        which=[s for s in SCENES if (s in TRAIN)==(split=='training')]
        for scope in ('balanced32','available'):
            for arm in ('selective','pool','force','open','local','noedge','plain','short'):
                for h in STEPS:
                    part=[]
                    for s in which:
                        for seed in ('11','29','47'):
                            exact=[r for r in choices if r['seed']==seed and r['scene']==s and r['arm']==arm and r['h']=='8']
                            assert len(exact)==8
                            q=[bank[s,r['index'],r['choice'],h] for r in exact if (s,r['index'],r['choice'],32 if scope=='balanced32' else h) in bank]
                            assert q
                            def n(key):return sum(int(t[key]) for t in q)
                            fix=n('fixed')-n('damaged')
                            eg=n('edge_fix')-n('edge_harm')
                            part.append(dict(samples=len(q),net=100*fix/n('valid'),edge=100*eg/n('edge'),
                                         interior=100*(fix-eg)/(n('valid')-n('edge')),active=sum(v['branch']!='D' for v in q)))
                    out.append(dict(split=split,scope=scope,arm=arm,h=h,starts=sum(r['samples'] for r in part)//3,
                        executed=sum(r['active'] for r in part),**{k:mean(t[k] for t in part) for k in ('net','edge','interior')}))
    publish(PUB,'extended',out)
    publish(PUB,'extended_forks',rows)
    for r in out:
        if r['split']=='dev' and r['scope']=='balanced32' and r['arm']=='selective':print(r)
if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='collect':collect()
    else:
        torch.cuda.set_per_process_memory_fraction(.03)
        for s in sys.argv[1:]:run(s)
