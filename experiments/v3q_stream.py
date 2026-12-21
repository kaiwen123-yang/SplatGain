"""A chronological replay with real abstention, stable child lineage and post-review re-association."""
import torch,cv2,numpy as np
from pathlib import Path
import json,os,sys,tempfile,fcntl,time
from hashlib import sha256
from experiments.v3p_protocol import DATA,TRAIN,SCENES,SeedMap,Origins,Ledger,sequence,features,ingest,record,digest
from experiments.v3p_stream import ORDER,checkpoint,save
from experiments.v3p_act import apply,commit_sources,observe
from experiments.v3q_train import load
from splatgain.v3p_rays import camera,packet,G
from splatgain.v3_learn_data import packed
from splatgain.v3q_policy import action,accepted,held,fit,charge,key,SKIP,FIXED,SEEDS,JOBS


def model(a,k,device='cuda'):
    name=key(a)
    if name=='direct':return None,''
    return load(name,k,device),digest(DATA/f'fit/{name}_{k}/model.pt')


def stats(a,plan,keep,stage,final,obs,tail):
    proposed,retained=charge(plan),charge(keep)
    assert ((keep<0)|(plan==keep)).all()
    assert proposed<=64 and retained<=min(proposed,64 if tail else 48)
    if a not in SKIP:assert proposed==64 and retained==(64 if tail else 48)
    for d,n in [(stage,proposed),(final,retained)]:assert int(d['use'].sum())+len(d['children'])==n
    assert set(final['parents'].tolist())<=set(stage['parents'].tolist())
    dropped=(plan>=0)&(keep<0)
    net=obs[:,0]-obs[:,1]
    return dict(writes=proposed,rolled=proposed-retained,retained=retained,
        initial_new=len(stage['children']),new=len(final['children']),old=int(final['use'].sum()),
        restored=int(final['revoke'].sum()),unused=64-proposed,stopped=int(proposed==0),empty=int(retained==0),
        positive_drop=int((dropped&(net>.0001)).sum()),negative_kept=int(((keep>=0)&(net<-.0001)).sum()),
        initial_move=int(np.linalg.norm(stage['delta'])>1.e-8),moved=int(np.linalg.norm(final['delta'])>1.e-8),
        reduced=int(0.<final['fraction']<1.),rays=final['tested'],gain=final['improvement'],
        mm=1000.*float(np.linalg.norm(final['delta'][:3])),deg=float(np.rad2deg(np.linalg.norm(final['delta'][3:]))),
        old_moves=int((final['shift'].abs()>1.e-7).sum()),new_moves=int((final['growth'].abs()>1.e-7).sum()),
        tail=int(tail))


@torch.inference_mode()
def run(s,a,k):
    net,sha=model(a,k)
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
        p=packet(state,features(ledger,book,old,state,fr,last),mid)
        if tail:p.inputs['allow'].zero_()
        plan,par=action(p,a,net)
        test=None if tail or a in (*FIXED,'fullstep') else held(packed(state.field),p,mid)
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
             writes=state.frames,writer=digest(Path(__file__)),policy=digest(Path('src/splatgain/v3q_policy.py')),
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
