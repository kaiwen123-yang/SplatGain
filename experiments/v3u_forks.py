"""Policy improvement using measured, continuous, counterfactual trajectories on D57."""
import cv2, torch, sys, os, time, hashlib
from pathlib import Path
import numpy as np
from experiments.v3p_protocol import (sequence,SeedMap,Origins,Ledger,ingest,record,features,
    DATA,SCENES,TRAIN,digest,publish,read)
from experiments.v3p_act import apply,observe,commit_sources,cached
from experiments.v3t_forks import SPEC,region_delta,render_dense
from experiments.v3t_stream import decide
from splatgain.v3t_learn import Selective
from splatgain.v3p_rays import prepare,camera
from splatgain.v3_learn_data import packed,visibility
from splatgain.v3r_policy import panel,fit,charge,accepted
from splatgain.v3u_local import proposals,review,encode,NAMES

PUB=Path(__file__).resolve().parents[1]/'results/v3u'
T=Path(os.environ['VT'])
BANK=DATA/'causal'
FOLLOW=('policy','isolated')
H=(5,7)
def signature():
    return hashlib.sha256(''.join(digest(p) for p in [Path(__file__),PUB.parents[1]/'src/splatgain/v3u_local.py',
        SPEC,PUB.parent/'v3t/models.csv']).encode()).hexdigest()

def frozen():
    path=T/'run/fit/selective_11/model.pt'
    rec,=[r for r in read(PUB.parent/'v3t/models.csv') if r['arm']=='selective' and r['seed']=='11']
    assert digest(path)==rec['model']
    model=Selective('selective')
    model.load_state_dict(torch.load(path,mmap=True,map_location='cpu',weights_only=True))
    model.tau=float(rec['threshold'])
    model.variant='selective'
    return model.eval().cuda()

def fork_memory(ledger,book):
    l,b=Ledger(),Origins()
    l.active,l.store=ledger.active.clone(),ledger.store.clone()
    b.last,b.born=book.last.copy(),book.born.copy()
    return l,b

def append(state,ledger,book,i,fr):
    old=state
    state=ingest(old,fr)
    record(ledger,old,state)
    book.record(old,state,i)
    return state

def packet(before,state,ledger,book,fr,prev,mid):
    raw=features(ledger,book,before,state,fr,prev)
    field=packed(state.field)
    w=visibility(field,raw['x']['ids'].numpy(),mid)
    p=prepare(field,raw['x'],raw['rev'],raw['prior'],raw['src'],w)
    return p,w,panel(field,p,mid,w)

def settle(state,p,g,plan,par,base,mid,end,rollback):
    stage=fit(p,'ddd',plan,par,g)
    trial=apply(state,p.x,stage)
    obs=observe(state,trial,p.x,camera(mid,stage['delta']),end)
    keep,audit=review(p,g,plan,base,stage,obs,enabled=rollback)
    assert charge(keep)==48 and ((keep<0)|(keep==plan)).all()
    out=fit(p,'ddd',keep,par,g)
    return keep,out,stage,obs,audit

def future(state,p,edit,l,b,later,net,mode,forced=None):
    # At 2 and 4 make a fresh transaction. Read depth at 5 and 7 before touching that frame.
    now=apply(state,p.x,edit)
    ids=p.x['ids'].numpy()
    results=[]
    trace=[]
    ledger,book=fork_memory(l,b)
    commit_sources(ledger,book,p.x,edit)
    next_frame=camera(later[0][1],edit['delta'])
    for h,(i,raw) in enumerate(later,1):
        if h==H[-1]:
            results.append(render_dense(now,raw))
            break
        fr=next_frame if h%2 else raw
        old=now
        now=append(old,ledger,book,i,fr)
        if h%2:
            prev=fr
            continue
        if h==6:continue
        mid,end=later[h][1],later[h+1][1]
        # Score the t+5 observation on the t+4 ingest, before preparing its t+5/t+6 transaction.
        if h==4:results.append(render_dense(now,mid))
        next_frame=mid
        if mode=='isolated':
            trace.append((0,0,0))
            continue
        q,w,g=packet(old,now,ledger,book,fr,prev,mid)
        if mode=='random':
            from splatgain.v3t_options import options
            plans,pars,_,allowed,_=options(q,fr,mid,w)
            choices=torch.where(allowed)[0][1:]
            j=int(choices[forced[h//2-1]%len(choices)]) if len(choices) and forced[h//2-1]>=0 else 0
            plan,par=plans[j],pars[j]
        else:
            plan,par,j,*_=decide(q,net if mode=='policy' else None,fr,mid,w)
        _,out,*_=settle(now,q,g,plan,par,plan,mid,end,False)
        oldids=set(ids.tolist())
        occupied=int(sum(int(v) in oldids for v in q.x['ids'][out['use']].tolist()))
        trace.append((j,occupied,out['audit']['changed_owner']))
        now=apply(now,q.x,out)
        commit_sources(ledger,book,q.x,out)
        next_frame=camera(mid,out['delta'])
    assert len(results)==len(trace)==2
    return results,trace,book.last[ids].copy()

def label(state,p,fr,later,l,b,net,extra=False):
    field=packed(state.field)
    mid,end=later[0][1],later[1][1]
    w=visibility(field,p.x['ids'].numpy(),mid)
    g=panel(field,p,mid,w)
    arg=proposals(p,fr,mid,w,g)
    (plans,allowed),pars,*_=arg
    x=encode(p,arg)
    trajectories={}
    audits=[]
    kept=[]
    reuse={}
    modes=FOLLOW+(('direct','random') if extra else ())
    for j,plan in enumerate(plans):
        keep,out,stage,obs,report=settle(state,p,g,plan,pars[j],plans[0],mid,end,True)
        key=keep.numpy().tobytes()
        if key not in reuse:
            actions={}
            for mode in modes:
                forced=None
                if mode=='random':
                    # Randomize intervention times and alternatives, preserve the two-step frequency.
                    count=sum(v[0]>0 for v in actions['policy'][1])
                    rng=np.random.default_rng([173,later[0][0],count])
                    forced=rng.permutation([int(rng.integers(0,100000)) for _ in range(count)]+[-1]*(2-count))
                actions[mode]=future(state,p,out,l,b,later,net,mode,forced)
            reuse[key]=actions
        trajectories[j]=reuse[key]
        kept.append(keep)
        audits.append([*report.values(),int((plan!=plans[0]).sum()),int((keep!=kept[0]).sum()),out['audit']['changed_owner']])
    targets=[]
    traces=[]
    for mode in modes:
        y=[]
        metrics=[]
        first=trajectories[0][mode]
        for j in range(8):
            r,tr,sources=trajectories[j][mode]
            y.append(torch.stack([region_delta(u,v) for u,v in zip(first[0],r,strict=True)]))
            metrics.append([*tr[0],*tr[1],int((sources!=first[2]).sum())])
        targets.append(torch.stack(y))
        traces.append(torch.tensor(metrics))
    y=torch.stack(targets)
    assert not y[:,0,:,:,:3].any() and y.isfinite().all()
    return dict(labels=y,inputs=x,plan=plans.to(torch.int8),keep=torch.stack(kept).to(torch.int8),
        audit=torch.tensor(audits),trace=torch.stack(traces),unique=len(reuse))

@torch.inference_mode()
def make(scene,part,shards,limit=0):
    assert scene in SCENES and 0<=part<shards
    sig=signature()
    items=[r for r in read(SPEC) if r['scene']==scene][part::shards]
    if limit:items=items[:limit]
    todo={int(r['index']):r for r in items}
    folder=BANK/scene
    folder.mkdir(parents=True,exist_ok=True)
    for i in list(todo):
        path=folder/f'{i}.pt'
        if path.exists():
            row=torch.load(path,map_location='cpu',weights_only=True)
            assert row['sig']==sig and row['prefix']==todo[i]['state']
            del todo[i]
    if not todo:return
    net=frozen()
    stamp,seq=sequence(scene)
    state=SeedMap(max_additions=3072)
    l,b=Ledger(),Origins()
    for t,(i,fr) in enumerate(seq.items()):
        state=append(state,l,b,i,fr)
        if i not in todo:continue
        start=time.monotonic()
        r=todo.pop(i)
        assert r['track']==stamp and r['state']==state.fingerprint
        raw=torch.load(DATA/f'prefix/{scene}/{i}.pt',weights_only=True,map_location='cpu')
        assert raw['meta']['role']==r['role'] and raw['meta']['state']==r['state']
        assert r['role']=='diagnostic' or scene in TRAIN
        assert raw['later']==list(seq)[t+1:t+9]
        p=cached(scene,i,raw)
        ids=p.x['ids']
        assert torch.equal(packed(state.field)[ids],p.x['p'])
        assert hashlib.sha256(ids.numpy().tobytes()+p.src.numpy().tobytes()).hexdigest()==r['source']
        result=label(state,p,fr,[(k,seq[k]) for k in raw['later']],l,b,net,r['role']=='diagnostic')
        path=folder/f'{i}.pt'
        tmp=path.with_suffix('.partial')
        torch.save(dict(prefix=r['state'],sig=sig,**result),tmp)
        tmp.rename(path)
        print(scene,part,i,result['unique'],len(todo),round(time.monotonic()-start,2),flush=True)
        if not todo:break
    assert not todo

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.035)
    make(sys.argv[1],*map(int,sys.argv[2:]))
