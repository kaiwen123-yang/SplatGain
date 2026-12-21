"""Chronological full-factorial replay. Frozen v3q weights and evolving prefixes."""
import torch,cv2,numpy as np
from pathlib import Path
import json,os,sys,tempfile,fcntl,time
from hashlib import sha256
from experiments.v3p_protocol import DATA,TRAIN,SCENES,SeedMap,Origins,Ledger,sequence,features,ingest,record,digest
from experiments.v3p_stream import ORDER,checkpoint,save
from experiments.v3p_act import apply,commit_sources,observe
from experiments.v3q_train import load
from experiments.v3q_stream import stats as original
from experiments.v3h_stream_report import read
from splatgain.v3p_rays import camera,prepare,G
from splatgain.v3_learn_data import packed,visibility
from splatgain.v3r_policy import ARMS,JOBS,SEEDS,providers,choose,compare,accepted,panel,charge,fit


def model(letter,k):
    arm=ARMS[letter]
    if arm=='direct':return None,''
    net=load(arm,k)
    want,=[r for r in read(Path(__file__).resolve().parents[1]/'results/v3q/models.csv')
           if r['arm']==arm and int(r['seed'])==k]
    sha=digest(DATA/f'fit/{arm}_{k}/model.pt')
    assert want['model']==sha
    return net,sha


def stats(a,plan,keep,stage,final,obs,tail):
    return dict(original(a,plan,keep,stage,final,obs,tail),**final['audit'],
                **{'initial_'+k:v for k,v in stage['audit'].items()})


def select(p,nets):
    return {key:compare(p,key,x[0]) for key,x in nets.items()}


def signature(nets,a):
    return '+'.join(nets[x][1] or 'direct' for x in providers(a))


@torch.inference_mode()
def run(s,a,k):
    nets={x:model(x,k) for x in sorted(set(providers(a)))}
    sha=signature(nets,a)
    net=nets[providers(a)[0]][0]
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
        plan,par=choose(p,a,select(p,nets))
        test=None if tail else panel(field,p,mid,w)
        stage=fit(p,a,plan,par,test,tail)
        trial=apply(state,p.x,stage)
        if tail:
            obs=torch.zeros(G,2)
            keep=plan;out=stage;new=trial
        else:
            obs=observe(state,trial,p.x,camera(mid,stage['delta']),end) if charge(plan) else torch.zeros(G,2)
            keep=accepted(p,a,net,plan,obs)
            out=fit(p,a,keep,par,test)
            new=apply(state,p.x,out)
        event=stats(a,plan,keep,stage,out,obs,tail)
        drop=p.x['ids'][stage['use']&~out['use']]
        for name in ('center','rgb','opacity_logit','log_scale'):
            assert torch.equal(getattr(state.field,name)[drop],getattr(new.field,name)[drop])
        assert np.array_equal(state.counts[drop.numpy()],new.counts[drop.numpy()])
        commit_sources(ledger,book,p.x,out)
        for j,parent in enumerate(out['parents'].numpy(),start=len(state.counts)):
            child.append((i,j,int(parent),int(book.last[parent])))
        assert len(book.born)==len(new.counts)
        pre.append(stage['pose'].numpy());post.append(out['pose'].numpy())
        actions.append(plan.numpy().astype('i1'));surviving.append(keep.numpy().astype('i1'))
        log.append(dict(index=i,**event,source=sha256(p.x['ids'].numpy().tobytes()+p.src.numpy().tobytes()).hexdigest()))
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
             writes=state.frames,writer=digest(Path(__file__)),policy=digest(Path('src/splatgain/v3r_policy.py')),
             log=digest(d/'events.csv'),edit=digest(d/'edit.npz'))
        save(d/'sealed.csv',[m])
        (d/'done.json').write_text(json.dumps(m))
        d.rename(target)
    print('sealed',s,a,k,len(child),sum(q['retained'] for q in log),sum(q['moved'] for q in log),flush=True)


def worker():
    torch.cuda.set_per_process_memory_fraction(.03)
    for a,k in JOBS:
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
    else:run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
