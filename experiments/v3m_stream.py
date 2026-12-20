"""Review at t+2 before integration. Restore t, then replay t+1 from its actual sensor."""
from pathlib import Path
from copy import copy
import os,fcntl,time,tempfile,json,sys
import cv2
import torch
import numpy as np
from experiments.v3i_learn_stream import Ledger
from experiments.v3m_train import load,SEEDS
from experiments.v3m_labels import apply,measure,losses
from experiments.v3l_external import SCENES,read
from experiments.v3h_learn_pair_render import image
from experiments.v3h_render import digest
from experiments.v3_map_seed import checkpoint,save
from splatgain.seedmap import SeedMap
from splatgain.v3l_learn import packet as features,Policy as Old
from splatgain.v3m_learn import decide,ARMS
from splatgain.v3m_gate import GATES,lock
from splatgain.v3_learn_data import TRAIN,sensor_stream,packet,packed,project,visibility

# All methods see the same clock, current/old evidence, capacity and review inputs.
METHODS=('dual','mlp','v3l','forced','mlpforced','noaudit','mlpnoaudit','signed','noedge','short','shuffled','actor','mlpactor')
GRID=[('plain',0),('direct',0),('directfixed',0),('directnoaudit',0)]+[(m,k) for k in SEEDS for m in METHODS]


def model(arm,k):
    arm=GATES.get(arm,arm)
    if arm in ('plain','direct','directfixed','directnoaudit'):return None,''
    if arm=='v3l':
        path=Path(os.environ['LAST'])/f'run/fit/trace_{k}/model.pt'
        expected,=[r for r in read(Path(__file__).resolve().parents[1]/'results/v3l/models.csv')
                   if r['arm']=='trace' and int(r['seed'])==k]
        if digest(path)!=expected['model']:raise ValueError('v3l')
        state=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        net=Old(**state['cfg']['network'])
        net.load_state_dict(state['state'])
        return net.cuda().eval(),expected['model']
    name=arm if arm in ARMS else 'mlp' if arm.startswith('mlp') else 'dual'
    return load(name,k,'cuda'),digest(Path('fit')/f'{name}_{k}/model.pt')


def propose(arm,net,f):
    if arm=='plain':return torch.full((204,),-1,dtype=torch.long)
    scores=None
    if net is not None:
        out=net({k:v.cuda() for k,v in f.items()})
        scores=tuple(t.cpu() for t in out)
    if arm in GATES:return lock(f,scores)
    return decide(f,scores,forced=arm in ('v3l','forced','mlpforced','directfixed'),
                  sites='direct' if arm in ('actor','mlpactor') else 'model')


def change(left,right):
    c,g,p,m=left
    d,h,q,v=right
    if not torch.equal(v,m):raise ValueError('different sensor masks')
    delta=(c-d)*m
    color=(p-q)*m
    counts=torch.stack([(m&~g&h).sum(1),(m&g&~h).sum(1),delta.relu().sum(1),(-delta).relu().sum(1),
                        color.relu().sum(1),(-color).relu().sum(1),m.sum(1)],1)
    return losses(counts)


def review(plain,edited,ids,view):
    # Hold pre-intervention centers fixed while requerying actual contributors.
    p=packed(plain.field)
    xy=project(p,view)[0][ids.numpy()]
    v=visibility(p,ids.numpy(),view)
    A=measure(image(p,view,xy,v),v)
    B=measure(image(packed(edited.field),view,xy,v),v)
    return change(A,B)


def ingest(state,view):
    result=copy(state)
    result.update(view)
    return result


def record(ledger,old,new):
    changed=np.flatnonzero(new.counts[:len(old.counts)]!=old.counts)
    ids=np.arange(len(new.counts))
    ledger.record(old,new,changed,ids,len(ids))


def settle(ledger,entry,next_view,last_view=None):
    plain,x,props,act,prior,edited,note,audit=entry
    keep=act.clone()
    if last_view is not None and audit and (act>=0).any():
        shadow=ingest(plain,next_view)
        live=ingest(edited,next_view)
        # Previous and current *sensor* views only. Neither one is an evaluation query.
        ab=review(plain,edited,x['ids'],next_view)+review(shadow,live,x['ids'],last_view)
        harm=(ab[:,1]>ab[:,0]+.0001)&(act>=0)
        keep[harm]=-1
        note.update(reviewed=int((act>=0).sum()),rolled=int(harm.sum()),
                    observed_gain=float(ab[act>=0,0].sum()),observed_harm=float(ab[act>=0,1].sum()))
    if not torch.equal(keep,act):
        edited=apply(plain,x,props,keep,prior) if (keep>=0).any() else plain
        note['replayed']=1
    # The UID ledger was held at the pre-action state until the review. Subsequent
    # births and association decisions are rebuilt only from accepted edits.
    ledger.active[x['ids'][keep==0]]=False
    note['retained']=int((keep>=0).sum())
    note['removed_sources']=int((keep==0).sum())
    if next_view is None:return edited
    result=ingest(edited,next_view)
    record(ledger,edited,result)
    return result


@torch.no_grad()
def run(s,arm,k):
    net,signature=model(arm,k)
    out=Path('maps')/s/f'{arm}_{k}'
    out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():raise ValueError('immutable result')
    tmp=Path(tempfile.mkdtemp(dir=out.parent,prefix=out.name+'.'))
    state=SeedMap(max_additions=3072)
    ledger=Ledger()
    prev=pending=middle=None
    timeline=[]
    events=[]
    track=Path('tracks')/(s+'.csv')
    for i,fr in sensor_stream(Path('data'),s,track,train=s in TRAIN):
        timeline.append((i,fr is not None))
        if fr is None:continue
        if pending is not None and middle is None:
            middle=fr
            prev=fr
            continue
        if pending is not None:
            state=settle(ledger,pending,middle,fr)
            pending=middle=None
        before=state
        state=ingest(before,fr)
        record(ledger,before,state)
        if prev is not None:
            x=packet(before,state,fr,prev,sites=204)
            rev=ledger.revisions(state,np.arange(len(state.counts)),x)
            f,props=features(x,rev)
            act=propose(arm,net,f)
            prior=ledger.store[x['ids'],:6]
            edited=apply(state,x,props,act,prior) if (act>=0).any() else state
            used=int((act>=0).sum())
            event=dict(index=i,offered=64,executed=used,skipped=64-used,reviewed=0,rolled=0,
                       retained=used,removed_sources=0,replayed=0,observed_gain=0.,observed_harm=0.,
                       unreviewed_tail=0)
            events.append(event)
            pending=state,x,props,act,prior,edited,event,not arm.endswith('noaudit')
        prev=fr
    if pending is not None:
        events[-1]['unreviewed_tail']=events[-1]['executed']
        state=settle(ledger,pending,middle)
    if state.frames!=sum(ok for _,ok in timeline) or len(events)!=state.frames//2:
        raise ValueError('sensor clock')
    if any(v['retained']+v['rolled']!=v['executed'] or v['executed']>64 for v in events):
        raise ValueError('budget')
    checkpoint(tmp/'map.npz',state)
    save(tmp/'events.csv',events)
    cfg=dict(scene=s,arm=arm,seed=k,model=signature,track_sha=digest(track),output_sha=state.fingerprint,
             points=len(state.counts),writes=state.frames,planned=len(timeline),writer=digest(Path(__file__)))
    save(tmp/'sealed.csv',[cfg])
    (tmp/'done.json').write_text(json.dumps(cfg))
    tmp.rename(out)
    print(s,arm,k,len(events),*(sum(r[v] for r in events) for v in ['executed','rolled','retained']),flush=True)


def worker(extra=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.029)
    order=['2_xyz','2_desk','3_long_office_household','1_room','1_xyz','1_desk','1_desk2']
    while True:
        pending=False
        progress=False
        grid=([('rulelock',0)]+[(a,k) for k in SEEDS for a in ('lock','mlplock')]) if extra else GRID
        for a,k in grid:
            if k and a!='v3l' and not extra:
                name=a if a in ARMS else 'mlp' if a.startswith('mlp') else 'dual'
                if not Path(f'fit/{name}_{k}/model.pt').exists():
                    result=Path(os.environ['BASE'])/f'log/sgm_fit_{name}.exit'
                    if result.is_file():raise RuntimeError('failed fit '+name)
                    pending=True
                    continue
            for s in order:
                if Path(f'maps/{s}/{a}_{k}/done.json').is_file():continue
                with open(f'locks/{s}_{a}_{k}','a') as f:
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if not Path(f'maps/{s}/{a}_{k}/done.json').is_file():run(s,a,k)
                    progress=True
                    break
            if progress:break
        if not progress:
            if not pending:return
            time.sleep(5)


if __name__=='__main__':worker('--locked' in sys.argv)
