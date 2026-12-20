"""Equal write transactions with delayed pair rollback and actual reassociation replay."""
from pathlib import Path
from copy import copy
import json,os,fcntl,tempfile,time,sys
import torch
import cv2
import numpy as np
from experiments.v3m_stream import record,ingest,review,Ledger,SCENES,sensor_stream,checkpoint,save,digest,read
from experiments.v3n_labels import context,intervene
from experiments.v3n_train import ARMS,SEEDS,load,TRAIN
from splatgain.seedmap import SeedMap
from splatgain.v3n_joint import select,materialize,BUDGET,REVERT
from splatgain.v3n_surface import Origins
from experiments.v3n_coupled import EXTRA,VARIANTS,joint_settle
from splatgain.v3m_learn import Policy as Previous
from splatgain.v3l_learn import packet as old_features

SECOND={'fusion':'fusion','fusionmlp':'fusionmlp','fusionbase':'fusion','fusionmlpbase':'fusionmlp'}
REVISIT=[(a,k) for k in SEEDS for a in SECOND]
METHODS=(*ARMS,'free','mlpfree','noroll','previous')
GRID=[('analytic',0),('analyticfree',0),('analyticnoroll',0)]+[(a,k) for k in SEEDS for a in METHODS]


def backbone(arm):
    if arm in SECOND:return SECOND[arm]
    if arm in VARIANTS:return VARIANTS[arm]
    if arm.startswith('analytic'):return 'analytic'
    if arm=='mlpfree':return 'mlp'
    if arm in ('free','noroll'):return 'joint'
    return arm


def network(arm,seed):
    tag=backbone(arm)
    if tag=='analytic':return None,''
    if arm in SECOND:
        from experiments.v3n_train_review import load as shared
        return shared(tag,seed,'cuda'),digest(Path('fit')/f'{tag}_{seed}/model.pt')
    if tag=='previous':
        p=Path(os.environ['PREV'])/f'run/fit/dual_{seed}/model.pt'
        r,=[r for r in read(Path(__file__).resolve().parents[1]/'results/v3m/models.csv')
            if r['arm']=='dual' and int(r['seed'])==seed]
        if digest(p)!=r['model']:raise ValueError('wrong historical model')
        chk=torch.load(p,weights_only=True,map_location='cpu',mmap=True)
        net=Previous(**chk['cfg']['network'])
        net.load_state_dict(chk['state'])
        return net.cuda().eval(),r['model']
    return load(tag,seed,'cuda'),digest(Path('fit')/f'{tag}_{seed}/model.pt')


def policy(arm,net,f,x,rev):
    if net is None:return f['score']
    if arm=='previous':
        old,_=old_features(x,rev)
        loc,val,_=net({k:t.cuda() for k,t in old.items()})
        # Use v3m individual predicted utilities on the same two UID locations.
        scores=val.cpu().reshape(102,2,4)
        both=(scores[:,0,:,None]+scores[:,1,None,:]).reshape(102,16)
        joint=torch.cat([both,both[:,-1:]],1)
        return joint+loc.cpu().reshape(102,2).sum(1,keepdim=True)
    return net({k:t.cuda() for k,t in f.items()})[0].cpu()


def verify_actions(choice,f):
    ids=torch.where(choice>=0)[0]
    if len(ids)!=BUDGET or not f['valid'][ids,choice[ids]].all():raise ValueError('wrong pair budget')
    return ids


def accept(arm,choice,changes):
    """Only whole patches are eligible for reassessment. Positive means improved."""
    active=torch.where(choice>=0)[0]
    delta=changes[:,0]-changes[:,1]
    order=active[delta[active].argsort(stable=True)]
    if arm.endswith('noroll'):drop=order[:0]
    elif arm.endswith('free'):drop=order[delta[order]<-1.e-4]
    else:drop=order[:REVERT]
    keep=choice.clone()
    keep[drop]=-1
    return keep,dict(reviews=2*len(active),rollback=2*len(drop),
                     unsupported=int((changes[active].sum(1)<1.e-6).sum()),
                     positive_dropped=int((delta[drop]>1.e-4).sum()),
                     harmful_dropped=int((delta[drop]<-1.e-4).sum()),
                     harmful_kept=int((delta[keep>=0]<-1.e-4).sum()))


def settle(arm,ledger,book,pending,middle,now=None):
    plain,x,props,choice,prior,live,event=pending
    kept=choice
    if now is not None:
        j,fr=middle
        # The second measurement can judge an earlier transaction but cannot write before it.
        control=ingest(plain,fr)
        branch=ingest(live,fr)
        delta=review(plain,live,x['ids'],fr)+review(control,branch,x['ids'],now)
        change=delta.reshape(102,2,2).sum(1)
        kept,stats=accept(arm,choice,change)
        event.update(stats)
        if not torch.equal(kept,choice):
            live=intervene(plain,x,props,kept,prior)
            event['replayed']=1
    else:event['tail']=64
    _,action=materialize(props,kept)
    ids=x['ids'][action==0]
    ledger.active[ids]=False
    book.remove(ids.numpy())
    event['retained']=int((action>=0).sum())
    event['removed']=len(ids)
    event['shared_fit']=int((kept==16).sum())
    if middle is None:return live
    j,fr=middle
    # Rebuild every dependent birth and match from the retained proposal set.
    after=ingest(live,fr)
    record(ledger,live,after)
    book.record(live,after,j)
    return after


@torch.no_grad()
def run(s,arm,k):
    net,signature=network(arm,k)
    out=Path('maps')/s/f'{arm}_{k}'
    out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():raise ValueError('immutable result')
    tmp=Path(tempfile.mkdtemp(dir=out.parent,prefix=out.name+'.'))
    state=SeedMap(max_additions=3072)
    ledger,book=Ledger(),Origins()
    prev=pending=middle=late=None
    timeline=[]
    events=[]
    track=Path('tracks')/(s+'.csv')
    for i,fr in sensor_stream(Path('data'),s,track,train=s in TRAIN):
        timeline.append((i,fr is not None))
        if fr is None:continue
        if pending is not None and middle is None:
            middle=(i,fr)
            prev=fr
            continue
        if pending is not None:
            if arm in VARIANTS or arm in SECOND:state,prev=joint_settle(arm,ledger,book,pending,middle,fr,late)
            else:state=settle(arm,ledger,book,pending,middle,fr)
            pending=middle=None
        before=state
        state=ingest(before,fr)
        record(ledger,before,state)
        book.record(before,state,i)
        if prev is not None:
            x,src,geo,f,props,prior=context(ledger,book,before,state,fr,prev)
            rev=ledger.revisions(state,np.arange(len(state.counts)),x)
            score=policy(arm,net,f,x,rev)
            choice=select(score,f['valid'])
            ids=verify_actions(choice,f)
            if np.any(src[ids.numpy(),0]==src[ids.numpy(),1]):raise ValueError('single source')
            live=intervene(state,x,props,choice,prior)
            different=(choice!=select(f['score'],f['valid']))
            event=dict(index=i,pairs=int(f['valid'].any(1).sum()),writes=64,reviews=0,rollback=0,retained=64,
                       unsupported=0,positive_dropped=0,harmful_dropped=0,harmful_kept=0,removed=0,
                       shared_fit=0,tail=0,replayed=0,different=int(different.sum()),
                       births_apart=int((book.born[x['ids'].numpy()].reshape(102,2)[ids.numpy(),0]!=
                                          book.born[x['ids'].numpy()].reshape(102,2)[ids.numpy(),1]).sum()))
            if arm in SECOND:
                late=(net,f) if not arm.endswith('base') else None
                event['review_changed']=0
            if arm in VARIANTS or arm in SECOND:event.update(shift_mm=0.,turn_deg=0.,plane_mm=0.,pose_response_mm=0.,reranked=0,moved=0)
            events.append(event)
            pending=state,x,props,choice,prior,live,event
        prev=fr
    if pending is not None:state=settle(arm,ledger,book,pending,middle)
    assert state.frames==sum(ok for _,ok in timeline) and len(events)==state.frames//2
    assert all(e['retained']+e['rollback']==64 and e['rollback']%2==0 for e in events)
    checkpoint(tmp/'map.npz',state)
    save(tmp/'events.csv',events)
    cfg=dict(scene=s,arm=arm,seed=k,model=signature,track_sha=digest(track),output_sha=state.fingerprint,
             points=len(state.counts),writes=state.frames,planned=len(timeline),writer=digest(Path(__file__)))
    save(tmp/'sealed.csv',[cfg])
    (tmp/'done.json').write_text(json.dumps(cfg))
    tmp.rename(out)
    print(s,arm,k,len(events),sum(t['rollback'] for t in events),flush=True)


def worker(extra=False,second=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.026)
    order=['2_xyz','2_desk','3_long_office_household','1_room','1_xyz','1_desk','1_desk2']
    while True:
        pending=progress=False
        for a,k in (REVISIT if second else EXTRA if extra else GRID):
            name=backbone(a)
            if second and not Path(f'fit/{name}_{k}/model.pt').exists():
                result=Path(os.environ['BASE'])/f'log/sgn_late_{name}_{k}.exit'
                if result.is_file():raise RuntimeError('failed review fit '+name)
                pending=True
                continue
            if name in ARMS and not Path(f'fit/{name}_{k}/model.pt').exists():
                result=Path(os.environ['BASE'])/f'log/sgn_fit_{name}.exit'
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
            time.sleep(6)


if __name__=='__main__':worker('--coupled' in sys.argv,'--review' in sys.argv)
