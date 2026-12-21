"""Cross-fit only the new intervention signal on the three permitted training streams."""
import os,sys,time,hashlib,torch
import numpy as np
from pathlib import Path
from experiments.v3t_forks import read,publish,DATA,TRAIN,SPEC,BANK,PUB,digest,signature,cached
from splatgain.v3t_options import choose_sets,NAMES
from splatgain.v3t_learn import Selective,select,learn,risk_adjusted,encode,ARMS,SEEDS,convert

VS=Path(os.environ['VS'])
PACK=DATA/'output/batch.pt'
EPOCHS=6
BS=6
def checksum():
    root=PUB.parents[1]
    return hashlib.sha256((signature()+''.join(digest(p) for p in [Path(__file__),
        root/'src/splatgain/v3t_learn.py',PUB/'forks.csv',PUB.parent/'v3s/models.csv'])).encode()).hexdigest()

def build():
    rows=read(SPEC)
    x=[];y=[];part=[]
    key=signature()
    for r in rows:
        s,i=r['scene'],int(r['index'])
        raw=torch.load(DATA/f'prefix/{s}/{i}.pt',weights_only=True,map_location='cpu')
        obj=torch.load(BANK/f'{s}/{i}.pt',weights_only=True,map_location='cpu')
        assert obj['source']==key and raw['meta']['state']==obj['prefix']==r['state']
        p=cached(s,i,raw)
        args=choose_sets(p,obj['cue'])
        assert torch.equal(args[0],obj['plan']) and torch.equal(args[3],obj['eligible'])
        x.append(encode(p,*args,obj['cue']))
        y.append(obj['labels'].float())
        part.append(list(TRAIN).index(s) if r['role']=='fit' else -1)
    assert len(rows)==344 and [part.count(t) for t in [-1,0,1,2]]==[56,96,96,96]
    data={k:torch.stack([f[k] for f in x]) for k in x[0]}
    assert all(t.isfinite().all() for t in data.values())
    tmp=PACK.with_suffix('.partial')
    torch.save(dict(sig=checksum(),x=data,y=torch.stack(y),part=torch.tensor(part)),tmp)
    tmp.rename(PACK)
    print('inputs',len(rows),'fit',len(rows)-part.count(-1),flush=True)

def subset(x,ids):return {k:v[ids] for k,v in x.items()}

def threshold(scores,eligible,utility):
    # Only the held-out predictions on FIT sequences. The v3s initial representation is shared.
    alt=scores.masked_fill(~eligible,-torch.inf).clone()
    alt[:,0]=-torch.inf
    best,j=alt.max(1)
    valid=best.isfinite()
    assert valid.any()
    candidates=torch.quantile(best[valid].clamp_min(0),torch.tensor([0.,.25,.5,.75,.9,1.])).tolist()+[0.]
    trials=[]
    for tau in sorted(set(candidates)):
        q=torch.where(best>tau,j,torch.zeros_like(j))
        gain=utility.gather(1,q[:,None]).flatten()
        # Equal sequence weighting. Zero-reference decline is allowed.
        trials.append((float(gain.mean()),float(tau),q))
    value,tau,chosen=max(trials,key=lambda t:(t[0],t[1]))
    return tau,chosen,value

def init(arm,k):
    torch.manual_seed(k)
    model=Selective(arm)
    src='pool' if arm=='pool' else 'relation'
    prev=VS/f'run/fit/{src}_{k}/model.pt'
    row,=[r for r in read(PUB.parent/'v3s/models.csv') if r['arm']==src and int(r['seed'])==k]
    assert digest(prev)==row['model']
    weights=torch.load(prev,weights_only=True,mmap=True,map_location='cpu')
    w={t:v for t,v in weights.items() if not t.startswith('output.')}
    missing=model.load_state_dict(w,strict=False)
    assert not missing.unexpected_keys
    assert all(t.startswith(('sense.','control_gate.','output.')) for t in missing.missing_keys)
    return model.cuda(),row['model']

def load(arm,k,device='cuda'):
    d=DATA/f'fit/{arm}_{k}'
    rec,=read(d/'receipt.csv')
    assert rec['source']==checksum() and rec['model']==digest(d/'model.pt')
    model=Selective(arm)
    model.load_state_dict(torch.load(d/'model.pt',weights_only=True,mmap=True,map_location='cpu'))
    model.tau=float(rec['threshold'])
    model.rates=torch.tensor([int(rec['n_'+n]) for n in NAMES])
    return model.eval().to(device)

@torch.inference_mode()
def predict(model,x,idx):
    return torch.cat([model(subset(x,idx[i:i+BS])) for i in range(0,len(idx),BS)])

def train(arm,k,pack):
    d=DATA/f'fit/{arm}_{k}'
    d.mkdir(exist_ok=True)
    if (d/'receipt.csv').exists():load(arm,k,'cpu');return
    torch.cuda.reset_peak_memory_stats()
    use=pack['part']>=0
    x={key:t[use].cuda() for key,t in pack['x'].items()}
    y=pack['y'][use].cuda()
    roles=pack['part'][use]
    assert len(y)==288 and (roles>=0).all()
    oof=torch.zeros(288,len(NAMES))
    seen=torch.zeros(288,dtype=torch.int32)
    log=[];start=time.monotonic()
    for fold in [0,1,2,-1]:
        net,parent=init(arm,k)
        net.train()
        ids=torch.where(roles!=fold)[0]
        opt=torch.optim.AdamW(net.parameters(),lr=1.2e-5,weight_decay=.01,fused=True)
        rng=torch.Generator().manual_seed(k)
        for epoch in range(EPOCHS):
            order=ids[torch.randperm(len(ids),generator=rng)]
            for batch in order.view(-1,BS):
                ix=batch.cuda()
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    pred=net(subset(x,ix))
                cost=learn(pred,y[ix],arm=='short')
                cost.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                log.append(dict(fold=fold,epoch=epoch+1,step=len(log)+1,objective=float(cost.detach()),
                                grad=float(grad),order='-'.join(map(str,batch.tolist()))))
            print(arm,k,fold,epoch+1,len(log),round(log[-1]['objective'],6),flush=True)
        if fold>=0:
            test=torch.where(roles==fold)[0]
            assert not torch.isin(test,ids).any()
            out=predict(net.eval(),x,test.cuda())
            oof[test]=risk_adjusted(out,arm=='short').cpu()
            seen[test]+=1
            del net,opt
    assert (seen==1).all() and oof.isfinite().all()
    assert len(log)==EPOCHS*(3*192+288)//BS
    true=risk_adjusted(convert(y),arm=='short').cpu()
    assert not true[:,0].any()
    tau,q,value=threshold(oof,x['eligible'].cpu(),true)
    assert all(t.isfinite().all() for t in net.parameters())
    torch.save(net.state_dict(),d/'model.partial')
    os.replace(d/'model.partial',d/'model.pt')
    publish(d,'steps',log)
    record=dict(arm=arm,seed=k,source=checksum(),parent=parent,model=digest(d/'model.pt'),
               trace=digest(d/'steps.csv'),steps=len(log),primary_steps=EPOCHS*288//BS,
               parameters=sum(t.numel() for t in net.parameters()),threshold=tau,
               fit_cross_value=value,seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated(),
               **{'n_'+name:int((q==i).sum()) for i,name in enumerate(NAMES)})
    publish(d,'receipt',[record])
    load(arm,k,'cpu')

def choose_one(model,b,force=False):
    return select(model(b),b['eligible'],model.tau,model.arm=='short',force)

@torch.inference_mode()
def check():
    pack=torch.load(PACK,weights_only=True,mmap=True,map_location='cpu')
    assert pack['sig']==checksum()
    idx=pack['part']<0
    x={key:v[idx].cuda() for key,v in pack['x'].items()}
    y=pack['y'][idx]
    spec=[r for r in read(SPEC) if r['role']=='diagnostic']
    assert len(spec)==56
    receipts=[];summary=[]
    for k in SEEDS:
        order=None
        for a in ARMS:
            d=DATA/f'fit/{a}_{k}'
            rec,=read(d/'receipt.csv')
            assert digest(d/'steps.csv')==rec['trace']
            curr=[z['order'] for z in read(d/'steps.csv')]
            if order is not None:assert curr==order
            order=curr
            receipts.append(rec)
            net=load(a,k)
            pred=predict(net,x,torch.arange(len(y),device='cuda'))
            assert pred.isfinite().all()
            for name in ([a,'force','open'] if a=='selective' else [a]):
                policy,gap=select(pred,x['eligible'],net.tau if name!='open' else 0.,a=='short',name=='force')
                for i,r in enumerate(spec):
                    c=int(policy[i])
                    for j,h in enumerate((4,8)):
                        t=y[i,c,j]
                        choices=y[i,:,j,:,0].sum(-1)-y[i,:,j,:,1].sum(-1)
                        assert int(x['eligible'][i,c])
                        summary.append(dict(scene=r['scene'],index=r['index'],arm=name,seed=k,h=h,choice=NAMES[c],
                            score=float(gap[i]),threshold=net.tau,valid=int(t[:,3].sum()),edge=int(t[0,3]),
                            fixed=int(t[:,0].sum()),damaged=int(t[:,1].sum()),edge_fix=int(t[0,0]),
                            edge_harm=int(t[0,1]),upper=int(choices[x['eligible'][i].cpu()].max())))
    assert len(summary)==2688 and len(receipts)==18 and len(set(r['parameters'] for r in receipts))==1
    publish(PUB,'models',receipts)
    publish(PUB,'diagnostic',summary)
    print('checked',len(receipts),len(summary))

if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='check':check()
    else:
        pack=torch.load(PACK,weights_only=True,mmap=True,map_location='cpu')
        assert pack['sig']==checksum() and sys.argv[1] in ARMS
        torch.cuda.set_per_process_memory_fraction(.11)
        for k in SEEDS:train(sys.argv[1],k,pack)
