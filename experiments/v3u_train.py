"""Train six matched models. Stream-wise thresholds never read a development score."""
import torch,time,numpy as np,os,sys,hashlib,gzip
from pathlib import Path
from experiments.v3u_pack import PACK,DATA,read,publish,PUB,SPEC,H,signature
from experiments.v3u_forks import digest,T
from experiments.v3t_train import subset,threshold
from splatgain.v3u_learn import Continuous,ARMS,SEEDS,learn,objective,scores,choose,NAMES
EPOCHS=6
BS=6

def checksum():
    files=[Path(__file__),PUB.parents[1]/'src/splatgain/v3u_learn.py',PUB/'branches.csv',PUB/'edits.csv']
    return hashlib.sha256((signature()+''.join(digest(p) for p in files)).encode()).hexdigest()

def init(arm,k):
    torch.manual_seed(k)
    net=Continuous(arm)
    source={'pool':'pool','local':'local'}.get(arm,'selective')
    path=T/f'run/fit/{source}_{k}/model.pt'
    ref,=[r for r in read(PUB.parent/'v3t/models.csv') if r['arm']==source and r['seed']==str(k)]
    assert digest(path)==ref['model']
    weights=torch.load(path,mmap=True,map_location='cpu',weights_only=True)
    missing=net.load_state_dict(weights,strict=False)
    assert not missing.unexpected_keys
    assert all(name.startswith(('support.','spread.','compress.','across.','refine.','regret.')) for name in missing.missing_keys)
    return net.cuda(),ref['model']

def load(arm,k,device='cuda'):
    path=DATA/f'fit/{arm}_{k}'
    row,=read(path/'receipt.csv')
    assert row['source']==checksum() and digest(path/'model.pt')==row['model']
    net=Continuous(arm)
    net.load_state_dict(torch.load(path/'model.pt',mmap=True,map_location='cpu',weights_only=True))
    net.tau=float(row['threshold'])
    net.rates=torch.tensor([int(row['n_'+n]) for n in NAMES])
    net.seed=k
    return net.eval().to(device)

@torch.inference_mode()
def predict(net,x,index):
    return torch.cat([scores(net(subset(x,index[i:i+BS])),net.arm) for i in range(0,len(index),BS)])

def train(arm,k,pack,initializer=init):
    dest=DATA/f'fit/{arm}_{k}'
    dest.mkdir(exist_ok=True)
    if (dest/'receipt.csv').exists():load(arm,k,'cpu');return
    torch.cuda.reset_peak_memory_stats()
    use=pack['part']>=0
    x={name:v[use].cuda() for name,v in pack['x'].items()}
    y=pack['y'][use,int(arm=='isolated')].cuda()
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
                loss=learn(pred,y[ix],f['eligible'],arm)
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
    true=objective(y).cpu()
    assert not true[:,0].any()
    tau,q,value=threshold(oof,x['eligible'].cpu(),true)
    check,_=choose(oof,x['eligible'].cpu(),tau,arm)
    assert torch.equal(check,q)
    assert all(t.isfinite().all() for t in net.parameters())
    torch.save(net.state_dict(),dest/'model.partial')
    os.replace(dest/'model.partial',dest/'model.pt')
    publish(dest,'steps',log)
    np.savez_compressed(dest/'calibration.npz',oof=oof.numpy(),order=roles.numpy(),selected=q.numpy(),actual=true.numpy())
    row=dict(arm=arm,seed=k,source=checksum(),parent=parent,model=digest(dest/'model.pt'),
             trace=digest(dest/'steps.csv'),folds=digest(dest/'calibration.npz'),steps=len(log),primary_steps=EPOCHS*288//BS,
             parameters=sum(t.numel() for t in net.parameters()),threshold=tau,fit_cross_value=value,
             seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated(),
             **{'n_'+name:int((q==i).sum()) for i,name in enumerate(NAMES)})
    publish(dest,'receipt',[row])
    load(arm,k,'cpu')

@torch.inference_mode()
def check(pack):
    ix=pack['part']<0
    x={name:v[ix].cuda() for name,v in pack['x'].items()}
    y=pack['diag']
    samples=[r for r in read(SPEC) if r['role']=='diagnostic']
    assert len(samples)==len(y)==56
    records=[];out=[]
    curve=PUB/'curves'
    curve.mkdir(exist_ok=True)
    for k in SEEDS:
        order=None
        for arm in ARMS:
            d=DATA/f'fit/{arm}_{k}'
            r,=read(d/'receipt.csv')
            assert r['trace']==digest(d/'steps.csv') and r['folds']==digest(d/'calibration.npz')
            steps=read(d/'steps.csv')
            current=[t['order'] for t in steps]
            if order is not None:assert current==order
            order=current
            blob=(d/'steps.csv').read_bytes()
            (curve/f'{arm}_{k}.csv.gz').write_bytes(gzip.compress(blob,mtime=0))
            assert gzip.decompress((curve/f'{arm}_{k}.csv.gz').read_bytes())==blob
            records.append(r)
            model=load(arm,k)
            value=predict(model,x,torch.arange(len(y),device='cuda')).cpu()
            allowed=x['eligible'].cpu()
            assert value.isfinite().all()
            for variant in (['joint','force','single','open'] if arm=='joint' else [arm]):
                choice,mark=choose(value,allowed,0. if variant=='open' else model.tau,variant)
                for i,s in enumerate(samples):
                    j=int(choice[i])
                    assert allowed[i,j]
                    for m,follow in enumerate(('policy','isolated','direct','random')):
                        for h,t in enumerate(H):
                            a=y[i,m,:,h]
                            v=a[j]
                            true=a[:,:,0].sum(1)-a[:,:,1].sum(1)
                            upper=true.masked_fill(~allowed[i],-torch.inf).max()
                            out.append(dict(scene=s['scene'],index=s['index'],arm=variant,seed=k,h=t,follow=follow,choice=NAMES[j],
                               score=float(mark[i]),threshold=0. if variant=='open' else model.tau,valid=int(v[:,3].sum()),
                               fixed=int(v[:,0].sum()),damaged=int(v[:,1].sum()),edge_fix=int(v[0,0]),edge_harm=int(v[0,1]),
                               upper=int(upper),missed=int(upper-true[j]),fix_gap=int(a[allowed[i],:,0].sum(1).max()-v[:,0].sum())))
    assert len(out)==56*3*9*4*2 and len(records)==18 and len(set(r['parameters'] for r in records))==1
    publish(PUB,'models',records)
    publish(PUB,'diagnostic',out)
    print('model count',len(records),'outcomes',len(out))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.105)
    data=torch.load(PACK,map_location='cpu',mmap=True,weights_only=True)
    assert data['sig']==signature()
    if sys.argv[1]=='check':check(data)
    else:
        assert sys.argv[1] in ARMS
        for seed in SEEDS:train(sys.argv[1],seed,data)
