"""One-time migration of pre-71d0633 derivative labels before any fit. Recompute all early policy labels."""
import os,hashlib,sys,subprocess,time,cv2,torch
from pathlib import Path
from experiments.v3u_forks import (DATA,TRAIN,SCENES,SPEC,BANK,PUB,signature,frozen,read,publish,sequence,
    SeedMap,Ledger,Origins,append,packet,cached,apply,commit_sources,fit,settle,packed,visibility,
    panel,region_delta,render_dense,camera,fork_memory,decide,digest,label)
from splatgain.v3t_options import options

OLD=DATA/'work'
def prior():
    prefix=subprocess.check_output(['git','show','71d063376d9c394d86a993d8e4d0997f2da67cde:experiments/v3u_forks.py'])
    return hashlib.sha256((hashlib.sha256(prefix).hexdigest()+''.join(digest(p) for p in [
        PUB.parents[1]/'src/splatgain/v3u_local.py',SPEC,PUB.parent/'v3t/models.csv'])).encode()).hexdigest()

def early(state,p,edit,l,b,later,net,traces):
    now=apply(state,p.x,edit)
    ledger,book=fork_memory(l,b)
    commit_sources(ledger,book,p.x,edit)
    mid=camera(later[0][1],edit['delta'])
    a=append(now,ledger,book,later[0][0],mid)
    second=later[1][1]
    zz=append(a,ledger,book,later[1][0],second)
    third,fourth=later[2][1],later[3][1]
    # No packet from t+4 is ever constructed by this replay.
    q,w,g=packet(a,zz,ledger,book,second,mid,third)
    plan,par,j,*_=decide(q,net,second,third,w)
    assert j==int(traces[0,0])
    results={}
    choices=[j,None] if len(traces)==2 else [j,None,0,int(traces[3,0])]
    plans,pars,_,ok,_=options(q,second,third,w)
    for key in choices:
        if key is None or key in results:continue
        assert ok[key]
        _,out,*_=settle(zz,q,g,plans[key],pars[key],plans[key],third,fourth,False)
        now=apply(zz,q.x,out)
        from experiments.v3p_protocol import ingest
        now=ingest(now,camera(third,out['delta']))
        now=ingest(now,fourth)
        results[key]=render_dense(now,later[4][1])
    return [None if key is None else results[key] for key in choices]

@torch.inference_mode()
def run(s,part,total):
    sig=signature()
    previous=prior()
    folders=BANK/s
    folders.mkdir(exist_ok=True,parents=True)
    rows=[r for r in read(SPEC) if r['scene']==s]
    validate={next(int(r['index']) for r in rows if r['role']==q) for q in set(r['role'] for r in rows)}
    todo={int(r['index']):r for r in rows[part::total]}
    net=frozen()
    stamp,seq=sequence(s)
    state=SeedMap(max_additions=3072)
    l,b=Ledger(),Origins()
    for t,(i,fr) in enumerate(seq.items()):
        state=append(state,l,b,i,fr)
        if i not in todo:continue
        r=todo.pop(i)
        dest=folders/f'{i}.pt'
        if dest.exists():
            assert torch.load(dest,map_location='cpu',weights_only=True)['sig']==sig
            continue
        src=OLD/s/f'{i}.pt'
        while not src.is_file():
            if (DATA.parent/'log/forks.exit').exists():raise ValueError('missing historic derivative')
            time.sleep(5)
        orig=torch.load(src,map_location='cpu',weights_only=True)
        assert orig['sig']==previous and orig['prefix']==r['state']==state.fingerprint and stamp==r['track']
        u=torch.load(DATA/f'prefix/{s}/{i}.pt',map_location='cpu',weights_only=True)
        assert u['later']==list(seq)[t+1:t+9]
        p=cached(s,i,u)
        later=list(seq.items())[t+1:t+9]
        field=packed(state.field)
        g=panel(field,p,later[0][1],visibility(field,p.x['ids'].numpy(),later[0][1]))
        memo={};runs=[]
        for j,keep in enumerate(orig['keep'].long()):
            key=keep.numpy().tobytes()
            if key not in memo:
                edit=fit(p,'ddd',keep,torch.zeros(102,9),g)
                memo[key]=early(state,p,edit,l,b,later,net,orig['trace'][:,j])
            runs.append(memo[key])
        assert len(memo)==orig['unique']
        truth=orig['labels'].clone()
        for mode in range(len(truth)):
            if mode==1:continue # no t+4 decision ever occurred under isolated fusion
            truth[mode,:,0]=torch.stack([region_delta(runs[0][mode],r[mode]) for r in runs])
        delta=int((truth[:,:,:,:,:2]!=orig['labels'][:,:,:,:,:2]).any(-1).any(-1).sum())
        assert torch.equal(truth[:,:,1],orig['labels'][:,:,1])
        if i in validate:
            canonical=label(state,p,fr,later,l,b,net,r['role']=='diagnostic')
            assert all(torch.equal(canonical[q],orig[q]) for q in ('keep','plan','audit','trace'))
            assert all(torch.equal(canonical['inputs'][q],v) for q,v in orig['inputs'].items())
            assert torch.equal(canonical['labels'],truth)
        tmp=dest.with_suffix('.partial')
        torch.save(dict(orig,labels=truth,sig=sig,retimed=delta,rechecked=int(i in validate)),tmp)
        os.replace(tmp,dest)
        print(s,part,i,len(todo),delta,i in validate,flush=True)
        if not todo:break

def audit():
    sig=signature()
    out=[]
    for r in read(SPEC):
        s,i=r['scene'],r['index']
        sample=torch.load(BANK/s/(i+'.pt'),map_location='cpu',weights_only=True)
        assert sample['sig']==sig and sample['prefix']==r['state']
        out.append(dict(scene=s,index=i,role=r['role'],early_changes=sample['retimed'],full_check=sample['rechecked']))
    assert sum(v['full_check'] for v in out)==10 and len(out)==344
    publish(PUB,'clock_check',out)
    print('valid',len(out),'changed early branch outcomes',sum(v['early_changes'] for v in out))
if __name__=='__main__':
    torch.set_num_threads(1);cv2.setNumThreads(1)
    if sys.argv[1]=='audit':audit()
    else:
        torch.cuda.set_per_process_memory_fraction(.03)
        run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
