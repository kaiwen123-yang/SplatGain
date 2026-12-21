"""Post-hoc matched one-edit losses. Same initialization and batch order as the corresponding primary arm."""
from pathlib import Path
import cv2,torch,hashlib,os,sys,gzip,fcntl,time
from statistics import mean
from experiments.v3u_train import init,load,BS,EPOCHS,subset,threshold,choose,predict,objective,checksum,Continuous,read,publish,DATA,SEEDS,PUB,signature,digest
from experiments.v3u_stream import ORDER,run,NAMES
from experiments.v3r_report import DEV,TRAIN,FIELDS
import numpy as np
from splatgain.v3u_contrast import robust_loss

B=Path(os.environ['BASE'])
assert DATA==B/'contrast' and DATA.resolve()==DATA and (DATA/'prefix').samefile(B/'run/prefix')
ARMS=('joint','pool')
def train(arm,k,pack,initializer=init):
    dest=DATA/f'fit/{arm}_{k}'
    dest.mkdir(exist_ok=True)
    if (dest/'receipt.csv').exists():
        rec,=read(dest/'receipt.csv')
        assert rec['rule']==digest(Path(__file__)) and rec['loss']==digest(PUB.parents[1]/'src/splatgain/v3u_contrast.py')
        load(arm,k,'cpu')
        return
    torch.cuda.reset_peak_memory_stats()
    use=pack['part']>=0
    x={name:v[use].cuda() for name,v in pack['x'].items()}
    y=pack['y'][use].cuda()
    roles=pack['part'][use]
    assert len(roles)==288 and all(int((roles==k).sum())==96 for k in range(3))
    oof=torch.zeros(len(roles),8)
    seen=torch.zeros(len(roles),dtype=torch.int32)
    log=[]
    start=time.monotonic()
    for fold in (0,1,2,-1):
        net,parent=initializer(arm,k)
        net.train()
        ids=torch.where(roles!=fold)[0]
        opt=torch.optim.AdamW([dict(params=[v for n,v in net.named_parameters() if n.startswith(('regret.','compress.','across.','refine.','support.','spread.'))],lr=8.e-5),
                               dict(params=[v for n,v in net.named_parameters() if not n.startswith(('regret.','compress.','across.','refine.','support.','spread.'))],lr=1.2e-5)],weight_decay=.01,fused=True)
        rng=torch.Generator().manual_seed(k)
        for epoch in range(EPOCHS):
            order=ids[torch.randperm(len(ids),generator=rng)]
            for batch in order.reshape(-1,BS):
                ix=batch.cuda()
                opt.zero_grad(set_to_none=True)
                f=subset(x,ix)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=net(f)
                loss=robust_loss(pred,y[ix],f['eligible'],arm)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                log.append(dict(fold=fold,epoch=epoch+1,step=len(log)+1,objective=float(loss.detach()),grad=float(grad),
                                order='-'.join(map(str,batch.tolist()))))
            print(arm,k,fold,epoch+1,len(log),round(log[-1]['objective'],6),flush=True)
        if fold>=0:
            test=torch.where(roles==fold)[0]
            assert not torch.isin(test,ids).any()
            oof[test]=predict(net.eval(),x,test.cuda()).cpu()
            seen[test]+=1
            del net,opt
    assert (seen==1).all() and oof.isfinite().all() and not oof[:,0].any()
    assert len(log)==EPOCHS*(3*192+288)//BS
    true=objective(y[:,0]).cpu()
    assert not true[:,0].any()
    tau,q,value=threshold(oof,x['eligible'].cpu(),true)
    check,_=choose(oof,x['eligible'].cpu(),tau,arm)
    assert torch.equal(check,q)
    assert all(t.isfinite().all() for t in net.parameters())
    torch.save(net.state_dict(),dest/'model.partial')
    os.replace(dest/'model.partial',dest/'model.pt')
    publish(dest,'steps',log)
    np.savez_compressed(dest/'calibration.npz',oof=oof.numpy(),order=roles.numpy(),selected=q.numpy(),actual=true.numpy())
    row=dict(arm=arm,seed=k,source=checksum(),parent=parent,rule=digest(Path(__file__)),loss=digest(PUB.parents[1]/"src/splatgain/v3u_contrast.py"),model=digest(dest/'model.pt'),
             trace=digest(dest/'steps.csv'),folds=digest(dest/'calibration.npz'),steps=len(log),primary_steps=EPOCHS*288//BS,
             parameters=sum(t.numel() for t in net.parameters()),threshold=tau,fit_cross_value=value,
             seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated(),
             **{'n_'+name:int((q==i).sum()) for i,name in enumerate(NAMES)})
    publish(dest,'receipt',[row])
    load(arm,k,'cpu')

def fit(arm):
    pack=torch.load(B/'run/output/batch.pt',map_location='cpu',mmap=True,weights_only=True)
    assert pack['sig']==signature() and arm in ARMS
    torch.cuda.set_per_process_memory_fraction(.095)
    for seed in SEEDS:train(arm,seed,pack)

def collect():
    models=[];rows=[];curves=PUB/'contrast_curves'
    curves.mkdir(exist_ok=True)
    for k in SEEDS:
        parents=set()
        orders=[]
        for a in ARMS:
            d=DATA/f'fit/{a}_{k}'
            r,=read(d/'receipt.csv')
            assert r['source']==checksum() and digest(d/'model.pt')==r['model'] and digest(d/'steps.csv')==r['trace']
            assert int(r['parameters'])==43572245 and int(r['steps'])==864
            order=[q['order'] for q in read(d/'steps.csv')]
            w=B/f'run/fit/{a}_{k}'
            assert order==[q['order'] for q in read(w/'steps.csv')]
            orders.append(order)
            parents.add(r['parent'])
            assert r['parent']==read(w/'receipt.csv')[0]['parent']
            assert r['rule']==digest(Path(__file__)) and r['loss']==digest(PUB.parents[1]/'src/splatgain/v3u_contrast.py')
            models.append(r)
            (curves/f'{a}_{k}.csv.gz').write_bytes(gzip.compress((d/'steps.csv').read_bytes(),mtime=0))
            for s in ORDER:
                v,=read(DATA/f'scores/{s}/{a}_{k}/summary.csv')
                old,=read(B/f'run/scores/{s}/anchor_0/summary.csv')
                assert all(v[t]==old[t] for t in ('track','queries','valid','planned','missing','views','writes','gsplat'))
                src=DATA/f'maps/{s}/{a}_{k}'
                m,=read(src/'sealed.csv')
                assert m['output_sha']==v['map_sha'] and m['model']==r['model'] and m['policy']==checksum()
                from experiments.v3q_report import quota
                with np.load(src/'edit.npz') as z:quota(a,z['actions'],z['kept'],read(src/'events.csv'))
                plain=np.fromfile(Path(os.environ['VR'])/f'run/scores/{s}/plain_0/correct.bin',dtype='u1')
                mask=np.fromfile(DATA/f'scores/{s}/{a}_{k}/correct.bin',dtype='u1')
                assert mask.shape==plain.shape
                say=np.array([t.bit_count() for t in range(256)])
                pct=lambda q:100*int(say[q].sum())/int(v['valid'])
                assert abs(pct(mask)-float(v['ok10_pct']))<1.e-7
                rows.append(dict(arm=a,seed=k,scene=s,field=v['map_sha'],views=v['views'],
                          **{f:float(v[f]) for f in FIELDS[:-2]},fix_pp=pct(mask&~plain),harm_pp=pct(plain&~mask)))
        assert len(parents)==2 and orders[0]==orders[1]
    results=[]
    for split,sites in [('dev',DEV),('training',TRAIN)]:
        for a in ARMS:
            q=[v for v in rows if v['arm']==a and v['scene'] in sites]
            results.append(dict(split=split,arm=a,**{k:mean(t[k] for t in q) for k in FIELDS}))
    for v in results:print(v)
    publish(PUB,'contrast_models',models)
    publish(PUB,'contrast_tum',rows)
    publish(PUB,'contrast_macro',results)
if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='fit':fit(sys.argv[2])
    elif sys.argv[1]=='check':collect()
    elif sys.argv[1]=='write':
        torch.cuda.set_per_process_memory_fraction(.035)
        for seed in SEEDS:
            for arm in ARMS:
                for s in ORDER:
                    if (DATA/f'maps/{s}/{arm}_{seed}/done.json').exists():continue
                    with (DATA/f'locks/{s}_{arm}_{seed}').open('a') as handle:
                        try:fcntl.flock(handle,fcntl.LOCK_NB|fcntl.LOCK_EX)
                        except BlockingIOError:continue
                        while Path('/sys/fs/cgroup/memory.stat').exists() and int(Path('/sys/fs/cgroup/memory.stat').read_text().split()[1])>94*1024**3:time.sleep(8)
                        if not (DATA/f'maps/{s}/{arm}_{seed}/done.json').exists():run(s,arm,seed)
    elif sys.argv[1]=='score':
        from experiments import v3u_eval as score
        score.JOBS=[(a,k) for k in SEEDS for a in ARMS]
        score.run(0,1)
