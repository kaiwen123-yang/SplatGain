"""Continuous local transactions. Review can drop only tested actions and re-solves from the original map."""
import cv2,torch,numpy as np
from pathlib import Path
import json,os,sys,tempfile,fcntl
from hashlib import sha256
from experiments.v3p_protocol import DATA,TRAIN,SCENES,SeedMap,Origins,Ledger,sequence,features,ingest,record,digest
from experiments.v3p_stream import ORDER,checkpoint,save
from experiments.v3p_act import apply,commit_sources,observe
from experiments.v3u_train import load as trained,checksum,read
from experiments.v3r_stream import stats
from splatgain.v3p_rays import camera,prepare,G
from splatgain.v3_learn_data import packed,visibility
from splatgain.v3r_policy import panel,charge,fit,samples
from splatgain.v3t_options import choose_sets
from splatgain.v3u_local import proposals,review,encode,NAMES
from splatgain.v3u_learn import choose,scores,SEEDS,ARMS,CONTROL

MODES=(*ARMS,*CONTROL)
JOBS=[('anchor',0),('analytic',0)]+[(a,k) for k in SEEDS for a in MODES]
def family(a):return 'joint' if a in CONTROL else a

def load(a,k):
    if a in ('analytic','anchor'):return None
    net=trained(family(a),k)
    net.variant=a
    return net

def weight(a,k):
    if a=='analytic':return 'measured'
    if a=='anchor':return 'direct'
    return digest(DATA/f'fit/{family(a)}_{k}/model.pt')

def analytic(p,g,plans,pars,allowed):
    # Costlier comparator. Solve and rerasterize all admissible proposals on the same two observed views.
    if g is None or g['raw'] is None:return 0,0.
    values=[]
    for plan,par,ok in zip(plans,pars,allowed,strict=True):
        v=samples(g,fit(p,'ddd',plan,par,g),p) if ok else None
        if v is None:values.append(-np.inf);continue
        reward=0.
        for left,right in zip(g['raw'],v,strict=True):
            reward+=int(right['good'].sum())-int(left['good'].sum())
            reward+=.1*float((left['loss']-right['loss']).sum())
        values.append(reward)
    if not np.isfinite(values[0]):return 0,0.
    j=int(np.argmax(values))
    return j,values[j]-values[0]

def decide(p,net,now,mid,w,g,a,tail=False,shared=None):
    if tail or a=='anchor':
        plans,pars,_,_=choose_sets(p,torch.zeros(G,24))
        return plans[0],pars[0],0,0.,0,0,plans[0],0
    args=proposals(p,now,mid,w,g) if shared is None else shared
    (plans,allowed),pars,q,cue,support,graph=args
    if a=='analytic':
        j,margin=analytic(p,g,plans,pars,allowed)
    elif a=='frequency':
        ids=p.x['ids'].numpy().tobytes()+p.src.numpy().tobytes()+bytes([net.seed])
        n=int.from_bytes(sha256(ids).digest()[:8],'big')%int(net.rates.sum())
        j=int(torch.searchsorted(net.rates.cumsum(0),n,right=True))
        if not allowed[j]:j=0
        margin=0.
    else:
        batch=encode(p,args)
        device=next(net.parameters()).device
        batch={k:v[None].to(device) for k,v in batch.items()}
        value=scores(net(batch),net.arm)
        j,margin=choose(value,batch['eligible'],net.tau,a)
        j,margin=int(j),float(margin)
    assert allowed[j] and charge(plans[j])==64
    return (plans[j],pars[j],j,margin,int((support.sum(1)>0).sum()),int((plans[j]!=plans[0]).sum()),plans[0],int((graph>0).sum()))

def writer_hash(a):
    return checksum() if a!='analytic' else digest(Path(__file__))

@torch.inference_mode()
def run(s,a,k):
    net=load(a,k)
    sha=weight(a,k)
    root=DATA/f'maps/{s}'
    root.mkdir(exist_ok=True)
    target=root/f'{a}_{k}'
    if target.exists():raise FileExistsError(target)
    stamp,frames=sequence(s)
    ids=list(frames)
    state=SeedMap(max_additions=3072)
    book,ledger=Origins(),Ledger()
    log=[];child=[];pre=[];post=[];actions=[];surviving=[]
    for t,i in enumerate(ids):
        if t and t%2==0:continue
        old=state
        fr=frames[i]
        state=ingest(old,fr)
        record(ledger,old,state)
        book.record(old,state,i)
        if not t:
            last=fr
            continue
        mid=frames[ids[t+1]] if t+1<len(ids) else None
        end=frames[ids[t+2]] if t+2<len(ids) else None
        tail=end is None
        raw=features(ledger,book,old,state,fr,last)
        x=raw['x']
        field=packed(state.field)
        w=visibility(field,x['ids'].numpy(),mid) if not tail else x['old']
        p=prepare(field,x,raw['rev'],raw['prior'],raw['src'],w)
        if tail:p.inputs['allow'].zero_()
        test=None if tail else panel(field,p,mid,w)
        plan,par,j,margin,support,changed,base,links=decide(p,net,fr,mid,w,test,a,tail)
        audit=dict(extra_drop=0,replacement=0,at_risk=0,protected=0,flips=0,fix_rays=0,harm_rays=0)
        stage=fit(p,'ddd',plan,par,test,tail)
        trial=apply(state,p.x,stage)
        if tail:
            obs=torch.zeros(G,2)
            keep=plan;out=stage;new=trial
        else:
            obs=observe(state,trial,p.x,camera(mid,stage['delta']),end) if charge(plan) else torch.zeros(G,2)
            keep,audit=review(p,test,plan,base,stage,obs,enabled=a!='no_undo')
            out=fit(p,'ddd',keep,par,test)
            new=apply(state,p.x,out)
        event=stats(a,plan,keep,stage,out,obs,tail)
        drop=p.x['ids'][stage['use']&~out['use']]
        for name in ('center','rgb','opacity_logit','log_scale'):
            assert torch.equal(getattr(state.field,name)[drop],getattr(new.field,name)[drop])
        assert np.array_equal(state.counts[drop.numpy()],new.counts[drop.numpy()])
        commit_sources(ledger,book,p.x,out)
        for born,parent in enumerate(out['parents'].numpy(),start=len(state.counts)):
            child.append((i,born,int(parent),int(book.last[parent])))
        assert len(book.born)==len(new.counts)
        pre.append(stage['pose'].numpy());post.append(out['pose'].numpy())
        actions.append(plan.numpy().astype('i1'));surviving.append(keep.numpy().astype('i1'))
        log.append(dict(index=i,selected=NAMES[j],margin=margin,edge_candidates=support,changed=changed,overlap=links,**audit,**event,source=sha256(p.x['ids'].numpy().tobytes()+p.src.numpy().tobytes()).hexdigest()))
        state=new
        if mid is not None:
            last=camera(mid,out['delta'])
            state=ingest(new,last)
            record(ledger,new,state)
            book.record(new,state,ids[t+1])
    assert state.frames==len(ids) and len(log)==len(ids)//2 and sum(x['tail'] for x in log)==1
    assert len(child)==sum(x['new'] for x in log)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        d=Path(temp)
        checkpoint(d/'map.npz',state)
        save(d/'events.csv',log)
        np.savez_compressed(d/'edit.npz',stage=pre,pose=post,actions=actions,kept=surviving,child=np.array(child,dtype='i8').reshape(-1,4))
        m=dict(scene=s,arm=a,seed=k,model=sha,track_sha=stamp,output_sha=state.fingerprint,points=len(state.counts),
             writes=state.frames,writer=digest(Path(__file__)),policy=writer_hash(a),
             log=digest(d/'events.csv'),edit=digest(d/'edit.npz'))
        if a=='anchor':
            reference,=read(Path(os.environ['VR'])/f'run/scores/{s}/ddd_0/summary.csv')
            assert m['output_sha']==reference['map_sha']
        save(d/'sealed.csv',[m])
        (d/'done.json').write_text(json.dumps(m))
        d.rename(target)
    print('sealed',s,a,k,len(child),sum(q['retained'] for q in log),sum(q['moved'] for q in log),flush=True)


def worker():
    torch.cuda.set_per_process_memory_fraction(.03)
    for a,k in JOBS[2:]:
        for s in ORDER:
            d=DATA/f'maps/{s}/{a}_{k}'
            if (d/'done.json').exists():continue
            with open(DATA/f'locks/{s}_{a}_{k}','a') as h:
                try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if not d.exists():run(s,a,k)


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='map':worker()
    elif sys.argv[1]=='analytic':
        for scene in ORDER[int(sys.argv[2])::int(sys.argv[3])]:
            if not (DATA/f'maps/{scene}/analytic_0/done.json').exists():run(scene,'analytic',0)
    else:run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
