"""Exact integer group allocation, selective deferral and two-step re-association."""
from pathlib import Path
import os,sys,time,json,fcntl,tempfile
import numpy as np
import cv2,torch
from experiments.v3o_labels import context,apply_plan
from experiments.v3o_train import SEEDS,ARMS,load
from experiments.v3n_stream import record,ingest,Ledger,Origins,SCENES,sensor_stream,SeedMap,TRAIN,save,checkpoint,digest
from experiments.v3m_stream import change
from experiments.v3m_labels import measure
from experiments.v3h_learn_pair_render import image
from splatgain.v3_learn_data import packed,project,visibility
from splatgain.v3o_groups import select,decide,totals,materialize
from splatgain.v3o_pose import trust,camera,capped

# A single dynamic queue covers the entire matrix. Never time out a write in progress.
MODES=('surface','mlp','passive','early','shuffled','local','blind','pair','wait','mlpwait','trust','mlptrust')
GRID=[('direct',0),('directwait',0),('directtrust',0)]+[(a,k) for k in SEEDS for a in MODES]+[(a,11) for a in ['cap1','cap5','cap20']]
COUPLED=('synchronized','mlpsync','directsync')
EXTRA=[('directsync',0)]+[(a,k) for k in SEEDS for a in ('synchronized','mlpsync')]
VARY=set(COUPLED)|{'trust','mlptrust','directtrust','cap1','cap5','cap20'}


def name(arm):
    if arm in ('dense','densemlp'):return arm
    if arm.startswith('direct'):return 'direct'
    if arm.startswith('mlp'):return 'mlp'
    return arm if arm in ARMS else 'surface'


def model(arm,k):
    key=name(arm)
    if key=='direct':return None,''
    if key in ('dense','densemlp'):
        from experiments.v3o_dense_fit import load as dense_load
        return dense_load(key,k,'cuda'),digest(Path(f'fit/{key}_{k}/model.pt'))
    return load(key,k,'cuda'),digest(Path(f'fit/{key}_{k}/model.pt'))


def propose(f,net,arm):
    if net is None:
        score=f['direct']
        heads=None
    else:
        value,signal=net({k:v.to(next(net.parameters()).device) for k,v in f.items()})
        score,heads=value.cpu(),signal.cpu()
    plan=decide(f,score)
    selected=plan>=0
    pos=plan.clamp_min(0)
    r=torch.arange(len(plan))
    if arm.endswith('wait'):
        # Reserve a removable set first: refusing a subset cannot make the retained quota infeasible.
        keep=score[r,pos]
        reserve=select(-keep,f['weight']*selected,8)
        x=f['context'][r,pos]
        disagree=(x[:,0]<x[:,1])|(x[:,4]<x[:,5])
        predicted=keep<=0. if heads is None else heads[r,pos,0]<=1.25*heads[r,pos,1]
        defer=reserve&(disagree|predicted)
        plan=plan.clone()
        plan[defer]=-1
    writes=int(f['weight'][plan>=0].sum())*2
    assert 48<=writes<=64 and (arm.endswith('wait') or writes==64)
    return plan


def assess(f,plan,evidence,net,arm):
    active=plan>=0
    size=f['weight']*active
    remove=int(size.sum())-24
    assert 0<=remove<=8
    instant=evidence[:,0]-evidence[:,1]
    future=torch.zeros_like(instant)
    if net is not None and arm not in ('blind','early'):
        pred=net.review(f,plan,evidence)
        future=.35*(pred[:,0]-pred[:,1])
    use=instant+future
    drop=select(-use,size,remove)
    old=select(-instant,size,remove)
    kept=plan.clone()
    kept[drop]=-1
    if int(f['weight'][kept>=0].sum())!=24:raise ValueError('commit quota')
    stats=dict(switches=int((drop&~old).sum()),positive=int((drop&(instant>1.e-4)).sum()),
               negative=int((drop&(instant<-.0001)).sum()),negative_kept=int(((kept>=0)&(instant<-.0001)).sum()),
               positive_uids=int(f['weight'][drop&(instant>.0001)].sum())*2,
               repairs=float(evidence[active,0].sum()),damages=float(evidence[active,1].sum()))
    return kept,stats


def actual_view(state,after,x,fr):
    p=packed(state.field)
    ids=x['ids'].numpy()
    xy=project(p,fr)[0][ids]
    v=visibility(p,ids,fr)
    return v,image(p,fr,xy,v),image(packed(after.field),fr,xy,v)


def evidence(f,v,a,b):
    left=measure(a,v)
    right=measure(b,v)
    ids=f['owner']
    keys=ids[:,None]*20000+v['uv'][:,:,1].long()*160+v['uv'][:,:,0].long()
    ok=left[-1]&(ids[:,None]>=0)
    _,first=np.unique(keys[ok].numpy(),return_index=True)
    mask=torch.zeros_like(ok).flatten()
    mask[torch.where(ok.flatten())[0][first]]=True
    mask=mask.reshape_as(ok)
    return totals(change((*left[:3],mask),(*right[:3],mask)),ids)


def move(arm,x,f,plan,first,fr,v,A,B):
    if arm not in VARY:return fr,{}
    if arm.startswith('cap'):
        from splatgain.v3n_profile import linearize
        # The reference camera-only profile has no free map offsets.
        P,_=linearize(x,v,A,B,np.zeros(102,bool),True)
        active=(plan[f['owner'].clamp_min(0)]>=0)&(f['owner']>=0)
        delta=capped(P.bounded(active.view(-1,2).any(1).numpy())[0],int(arm[3:]))
        return camera(fr,delta),dict(admitted=int(np.linalg.norm(delta)>0),shift_mm=1000*np.linalg.norm(delta[:3]),
                               turn_deg=np.rad2deg(np.linalg.norm(delta[3:])))
    delta,info=trust(v,B,first.pose,fr.pose)
    return camera(fr,delta),dict(admitted=info['admitted'],shift_mm=info['actual_mm'],
                            turn_deg=np.rad2deg(np.linalg.norm(delta[3:])),tiles=info['tiles'],rank=info['rank'],
                            parallax=info['parallax'],votes=info['votes'])


def settle(state,pending,fr,ledger,book,middle,arm,net):
    x,src,f,table,kinds,plan,prior,branch,event,first=pending
    keep=plan
    replay=None
    if fr is not None:
        i,mid=middle
        v,a,b=actual_view(state,branch,x,mid)
        original=mid
        if arm in COUPLED:
            delta,trust_log=trust(v,b,first.pose,mid.pose)
            event['pre_admitted']=trust_log['admitted']
            if trust_log['admitted']:
                mid=camera(mid,delta)
                v,a,b=actual_view(state,branch,x,mid)
        early=evidence(f,v,a,b)
        late=evidence(f,*actual_view(ingest(state,mid),ingest(branch,mid),x,fr))
        keep,diagnostics=assess(f,plan,(early+late)*.5,net,arm)
        event.update(diagnostics)
        event['rolled']=event['writes']-48
        if event['rolled']:branch=apply_plan(state,x,f,table,kinds,keep,prior)
        if arm in VARY:
            view=actual_view(state,branch,x,original)
            # Always decide which actions survive before solving the camera-only control.
            replay,info=move(arm,x,f,keep,first,original,*view)
            event.update(info)
    else:event['tail']=1
    pts,code=materialize(f,table,kinds,keep)
    undo=x['ids'][code==0]
    ledger.active[undo]=False
    book.remove(undo.numpy())
    event.update(retained=int((code>=0).sum()),removed=len(undo),groups=int((keep>=0).sum()),
                 joint=int((keep>=7).sum()))
    for w in range(1,5):
        event[f'kept_{w*2}']=int(((keep>=0)&(f['weight']==w)).sum())
    if middle is None:return branch,None
    i,mid=middle
    replay=mid if replay is None else replay
    result=ingest(branch,replay)
    record(ledger,branch,result)
    book.record(branch,result,i)
    return result,replay


@torch.no_grad()
def run(s,arm,k):
    net,signature=model(arm,k)
    final=Path('maps')/s/f'{arm}_{k}'
    final.parent.mkdir(exist_ok=True,parents=True)
    if final.exists():raise ValueError('immutable output')
    tmp=Path(tempfile.mkdtemp(dir=final.parent,prefix=final.name+'.'))
    state=SeedMap(max_additions=3072)
    book,ledger=Origins(),Ledger()
    pending=prev=middle=None
    timeline=[]
    events=[]
    track=Path('tracks')/(s+'.csv')
    for i,fr in sensor_stream(Path('data'),s,track,train=s in TRAIN):
        timeline.append((i,fr is not None))
        if fr is None:continue
        if pending is not None and middle is None:
            middle=(i,fr)
            continue
        if pending is not None:
            state,prev=settle(state,pending,fr,ledger,book,middle,arm,net)
            pending=middle=None
        before=state
        state=ingest(before,fr)
        record(ledger,before,state)
        book.record(before,state,i)
        if prev is not None:
            x,src,f,q,types,prior=context(ledger,book,before,state,fr,prev,arm=='pair')
            plan=propose(f,net,arm)
            live=apply_plan(state,x,f,q,types,plan,prior)
            written=int(f['weight'][plan>=0].sum())*2
            note=dict(index=i,opportunities=64,writes=written,waiting=64-written,rolled=0,retained=written,
                  switches=0,positive=0,negative=0,negative_kept=0,positive_uids=0,repairs=0.,damages=0.,
                  groups=0,joint=0,tail=0,removed=0,admitted=0,shift_mm=0.,turn_deg=0.,tiles=0,rank=0,parallax=0.,votes=0)
            if arm in COUPLED:note['pre_admitted']=0
            for w in range(1,5):
                note[f'available_{w*2}']=int((f['weight']==w).sum())
                note[f'kept_{w*2}']=0
            events.append(note)
            pending=x,src,f,q,types,plan,prior,live,note,fr
        prev=fr
    if pending is not None:
        state,_=settle(state,pending,None,ledger,book,middle,arm,net)
    assert state.frames==sum(ok for _,ok in timeline) and len(events)==state.frames//2
    assert all(t['writes']-t['rolled']==t['retained'] and (t['retained']==48 or t['tail']) for t in events)
    checkpoint(tmp/'map.npz',state)
    save(tmp/'events.csv',events)
    cfg=dict(scene=s,arm=arm,seed=k,model=signature,track_sha=digest(track),output_sha=state.fingerprint,
             points=len(state.counts),writes=state.frames,planned=len(timeline),writer=digest(Path(__file__)))
    save(tmp/'sealed.csv',[cfg])
    (tmp/'done.json').write_text(json.dumps(cfg))
    tmp.rename(final)
    print(s,arm,k,len(events),sum(q['rolled'] for q in events),flush=True)


def worker(sync=False):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.026)
    order=['2_xyz','2_desk','3_long_office_household','1_room','1_xyz','1_desk','1_desk2']
    while True:
        waiting=progress=False
        for a,k in (EXTRA if sync else GRID):
            key=name(a)
            if key in ARMS and not Path(f'fit/{key}_{k}/model.pt').exists():
                if (Path(os.environ['BASE'])/f'log/sgo_fit_{key}.exit').is_file():raise RuntimeError('failed training')
                waiting=True
                continue
            for s in order:
                done=Path(f'maps/{s}/{a}_{k}/done.json')
                if done.exists():continue
                with open(f'locks/{s}_{a}_{k}','a') as f:
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if not done.exists():run(s,a,k)
                    progress=True
                    break
            if progress:break
        if not progress:
            if not waiting:break
            time.sleep(5)


if __name__=='__main__':worker('--sync' in sys.argv)
