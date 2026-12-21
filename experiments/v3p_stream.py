"""Causal mapping with reversible split births. No reference pose or query in the writer."""
import os,sys,fcntl,tempfile,json,time
from hashlib import sha256
from pathlib import Path
import torch,numpy as np,cv2
from experiments.v3p_protocol import DATA,TRAIN,SCENES,SeedMap,Ledger,Origins,ingest,record,sequence,features,digest
from experiments.v3p_act import decide,review,commit_sources,apply,observe
from experiments.v3p_train import SEEDS,ARMS,load
from experiments.v3_map_seed import checkpoint,save
from splatgain.v3p_rays import camera,packet,BIRTH
from splatgain.v3p_solve import realize

# Direct is deterministic and never counted as three new fits.
DIRECT=('direct','directfix','directold')
CROSS=('shared','sharedmlp')
LEARN=(*ARMS,'freeze','mlpfix','old','mlpold','blind',*CROSS)
GRID=[('direct',0)]+[(a,k) for k in SEEDS for a in LEARN]+[(a,0) for a in ('directfix','directold','motion')]
ORDER=['2_xyz','2_desk','3_long_office_household','1_room','1_xyz','1_desk','1_desk2']
HEADS=('coupled','mlp','direct')
NOSPLIT=('directold','old','mlpold')
FREEZE=('freeze','mlpfix','directfix')


def key(a):
    if a in ARMS:return a
    if a in DIRECT or a=='motion':return 'direct'
    return 'mlp' if a in ('mlpfix','mlpold','sharedmlp') else 'coupled'


def model(a,k,device='cuda'):
    arm=key(a)
    if arm=='direct':return None,''
    return load(arm,k,device),digest(Path('fit')/f'{arm}_{k}/model.pt')


def known(s,arm):
    if arm in (*CROSS,'motion'):
        with np.load(DATA/f'maps/{s}/direct_0/motion.npz') as d:
            return {int(i):(torch.from_numpy(x),torch.from_numpy(y)) for i,x,y in zip(d['ids'],d['stage'],d['final'],strict=True)}
    return {}


def policy(p,net,arm):
    plan,par,score=decide(p,net,arm not in NOSPLIT,arm in FREEZE)
    return plan,par


def settle(p,net,arm,plan,observed):
    return review(p,net,plan,observed,arm not in NOSPLIT,arm in FREEZE,arm=='blind')


def stats(plan,keep,stage,final,obs,tail):
    w,n=int(stage['use'].sum()),len(stage['children'])
    m,k=int(final['use'].sum()),len(final['children'])
    assert w+n==64 and m+k==(64 if tail else 48)
    assert ((keep<0)|(plan==keep)).all()
    assert set(final['parents'].tolist())<=set(stage['parents'].tolist())
    dropped=(plan>=0)&(keep<0)
    d=final['delta']
    return dict(writes=w+n,rolled=w+n-m-k,retained=m+k,initial_old=w,initial_new=n,old=m,new=k,
                old_rolled=w-m,new_rolled=n-k,source_undo=int(final['revoke'].sum()),
                old_moved=int((final['shift'].abs()>1e-7).sum()),children_moved=int((final['growth'].abs()>1e-7).sum()),
                shifted=int(np.linalg.norm(d)>1.e-8),shift_mm=float(np.linalg.norm(d[:3])*1000),
                turn_deg=float(np.rad2deg(np.linalg.norm(d[3:]))),
                positive_rolled=int((dropped&(obs[:,0]>obs[:,1]+1.e-4)).sum()),
                negative_kept=int(((keep>=0)&(obs[:,0]+1.e-4<obs[:,1])).sum()),
                old_mm=float(1000*final['shift'].abs().sum()),new_mm=float(1000*final['growth'].abs().sum()),
                tail=int(tail))


@torch.no_grad()
def run(s,arm,k):
    net,msha=model(arm,k)
    target=DATA/f'maps/{s}/{arm}_{k}'
    if target.exists():raise ValueError('sealed output')
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp=Path(tempfile.mkdtemp(dir=target.parent,prefix=target.name+'.'))
    signature,seq=sequence(s)
    ids=list(seq)
    forced=known(s,arm)
    state=SeedMap(max_additions=3072)
    book,ledger=Origins(),Ledger()
    events,pre,post,indices,lineage=[],[],[],[],[]
    prev=None
    for t,i in enumerate(ids):
        if t>1 and t%2==0:continue
        before=state
        fr=seq[i]
        state=ingest(before,fr)
        if arm!='motion':
            record(ledger,before,state)
            book.record(before,state,i)
        if t==0:
            prev=fr
            continue
        mid=seq[ids[t+1]] if t+1<len(ids) else None
        end=seq[ids[t+2]] if t+2<len(ids) else None
        tail=end is None
        freeze=arm in FREEZE or tail
        if arm=='motion':
            x,y=forced[i]
            pre.append(x.numpy())
            post.append(y.numpy())
            indices.append(i)
            from splatgain.v3p_rays import SCALE
            event=dict(index=i,writes=0,rolled=0,retained=0,initial_old=0,initial_new=0,
                       old=0,new=0,old_rolled=0,new_rolled=0,source_undo=0,old_moved=0,children_moved=0,
                       shifted=int(y.norm()>1.e-8),shift_mm=float(3*y[:3].norm()),
                       turn_deg=float(np.rad2deg(.0015*y[3:].norm().item())),positive_rolled=0,negative_kept=0,
                       old_mm=0.,new_mm=0.,tail=int(tail))
            events.append(event)
            if mid is not None:state=ingest(state,camera(mid,(y*y.new_tensor(SCALE)).numpy()))
            continue
        raw=features(ledger,book,before,state,fr,prev)
        p=packet(state,raw,mid)
        if tail:p.inputs['allow'].zero_()
        plan,par=policy(p,net,arm)
        x,y=forced.get(i,(None,None))
        stage=realize(p,plan,par,freeze,x)
        live=apply(state,p.x,stage)
        if tail:
            obs=torch.zeros(102,2)
            keep,final=plan,stage
            committed=live
        else:
            obs=observe(state,live,p.x,camera(mid,stage['delta']),end)
            keep,_=settle(p,net,arm,plan,obs)
            final=realize(p,keep,par,freeze,y)
            committed=apply(state,p.x,final)
        event=stats(plan,keep,stage,final,obs,tail)
        old_size=len(state.counts)
        assert len(committed.counts)==old_size+event['new']
        rollback=p.x['ids'][stage['use']&~final['use']]
        assert np.array_equal(state.counts[rollback.numpy()],committed.counts[rollback.numpy()])
        for attr in ('center','log_scale','opacity_logit','rgb'):
            assert torch.equal(getattr(state.field,attr)[rollback],getattr(committed.field,attr)[rollback])
        commit_sources(ledger,book,p.x,final)
        assert len(book.born)==len(committed.counts)
        indices.append(i)
        pre.append(stage['pose'].numpy());post.append(final['pose'].numpy())
        added=final['parents'].numpy()
        lineage.extend((i,int(uid),int(parent),int(book.last[parent])) for uid,parent in
                       enumerate(added,start=old_size))
        events.append(dict(index=i,**event,source=sha256(p.x['ids'].numpy().tobytes()+p.src.numpy().tobytes()).hexdigest(),
                           offer=sha256(plan.numpy().tobytes()).hexdigest(),accepted=sha256(keep.numpy().tobytes()).hexdigest()))
        state=committed
        if mid is not None:
            prev=camera(mid,final['delta'])
            state=ingest(committed,prev)
            record(ledger,committed,state)
            book.record(committed,state,ids[t+1])
    assert state.frames==len(ids) and len(events)==state.frames//2 and sum(v['tail'] for v in events)==1
    assert len(lineage)==sum(e['new'] for e in events) and len(set(v[1] for v in lineage))==len(lineage)
    if forced:assert set(indices)==set(forced)
    checkpoint(tmp/'map.npz',state)
    save(tmp/'events.csv',events)
    np.savez(tmp/'motion.npz',ids=indices,stage=pre,final=post)
    np.savez(tmp/'lineage.npz',child=np.asarray(lineage,dtype='i8').reshape(-1,4))
    meta=dict(scene=s,arm=arm,seed=k,model=msha,track_sha=signature,output_sha=state.fingerprint,
              points=len(state.counts),writes=state.frames,writer=digest(Path(__file__)),events=digest(tmp/'events.csv'),
              lineage=digest(tmp/'lineage.npz'),poses=digest(tmp/'motion.npz'))
    save(tmp/'sealed.csv',[meta])
    (tmp/'done.json').write_text(json.dumps(meta))
    tmp.rename(target)
    print('sealed',s,arm,k,len(events),len(lineage),flush=True)


def worker():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.03)
    while True:
        pending=False
        progress=False
        for a,k in GRID:
            tag=key(a)
            if tag!='direct' and not Path(f'fit/{tag}_{k}/model.pt').exists():
                receipt=Path(os.environ['BASE'])/f'log/sgp_fit_{tag}.exit'
                if receipt.exists():raise RuntimeError('missing '+tag)
                pending=True
                continue
            for s in ORDER:
                dest=DATA/f'maps/{s}/{a}_{k}'
                if (dest/'done.json').exists():continue
                if a in (*CROSS,'motion') and not (DATA/f'maps/{s}/direct_0/done.json').exists():
                    pending=True
                    continue
                with open(DATA/f'locks/{s}_{a}_{k}','a') as h:
                    try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if not dest.exists():
                        run(s,a,k)
                        progress=True
        if not pending:return
        if not progress:time.sleep(4)


if __name__=='__main__':worker()
