"""Train matched set-value predictors. Diagnostic scores never select a model."""
import sys,os,time,hashlib
from pathlib import Path
import torch
import numpy as np
from experiments.v3p_protocol import DATA,read,publish,TRAIN,digest
from experiments.v3p_act import cached
from experiments.v3s_forks import PUB,SPEC,BANK,signature
from splatgain.v3s_options import choices,NAMES
from splatgain.v3s_learn import Conditional,encode,rank,loss,ARMS,SEEDS

EPOCHS=8
BS=4
PACK=DATA/'output/batch.pt'
def checksum():
    paths=[Path(__file__),PUB.parents[1]/'src/splatgain/v3s_learn.py',PUB/'forks.csv']
    return hashlib.sha256((signature()+''.join(map(digest,paths))).encode()).hexdigest()

def build():
    rows=read(SPEC)
    f=[];labels=[]
    sig=signature()
    for r in rows:
        s,i=r['scene'],int(r['index'])
        raw=torch.load(DATA/f'prefix/{s}/{i}.pt',weights_only=True,map_location='cpu')
        obj=torch.load(BANK/f'{s}/{i}.pt',weights_only=True,map_location='cpu')
        assert obj['source']==sig and raw['meta']['state']==obj['prefix']==r['state']
        p=cached(s,i,raw)
        args=choices(p)
        assert torch.equal(args[0],obj['plan'])
        f.append(encode(p,*args))
        labels.append(obj['labels'])
    good=torch.tensor([r['role']=='fit' for r in rows],dtype=torch.bool)
    assert len(rows)==344 and good.sum()==288 and all(r['scene'] in TRAIN for r in rows if r['role']=='fit')
    data={k:torch.stack([b[k] for b in f]) for k in f[0]}
    assert all(x.isfinite().all() for x in data.values())
    tmp=PACK.with_suffix('.part')
    torch.save(dict(sig=checksum(),x=data,y=torch.stack(labels),good=good),tmp)
    tmp.rename(PACK)
    print('batch',len(rows),PACK.stat().st_size)

def load(arm,k,device='cuda'):
    d=DATA/f'fit/{arm}_{k}'
    info,=read(d/'receipt.csv')
    path=d/'model.pt'
    assert digest(path)==info['model'] and info['source']==checksum()
    net=Conditional(arm)
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu',mmap=True))
    return net.eval().to(device)

def train(arm,k):
    assert k in SEEDS and arm in ARMS
    torch.manual_seed(k)
    d=DATA/f'fit/{arm}_{k}'
    if (d/'receipt.csv').exists():load(arm,k,'cpu');return
    d.mkdir(exist_ok=True)
    pack=torch.load(PACK,weights_only=True,map_location='cpu',mmap=True)
    assert pack['sig']==checksum()
    good=pack['good']
    base='mlp' if arm=='pool' else 'joint'
    source=DATA/f'fit/{base}_{k}/model.pt'
    ref,=[r for r in read(PUB.parent/'v3q/models.csv') if r['arm']==base and int(r['seed'])==k]
    assert digest(source)==ref['model']
    net=Conditional(arm)
    raw=torch.load(source,weights_only=True,map_location='cpu',mmap=True)['state']
    shared={key:value for key,value in raw.items() if key.startswith(('embed.','view.','blocks.'))}
    change=net.load_state_dict(shared,strict=False)
    assert not change.unexpected_keys and all(n.startswith(('control.','relation.','pre.','output.')) for n in change.missing_keys)
    net.cuda()
    # Both families use the same input tensors, schedule and newly initialized readout.
    opt=torch.optim.AdamW(net.parameters(),lr=1.4e-5,weight_decay=.01,fused=True)
    x={key:v[good].cuda() for key,v in pack['x'].items()}
    y=pack['y'][good].cuda()
    log=[];start=time.monotonic()
    rng=torch.Generator().manual_seed(k)
    for epoch in range(EPOCHS):
        order=torch.randperm(len(y),generator=rng).view(-1,BS)
        for ix in order:
            ids=ix.cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net({name:v.index_select(0,ids) for name,v in x.items()})
            value=loss(pred,y.index_select(0,ids),arm=='short')
            value.backward()
            grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            log.append(dict(epoch=epoch+1,step=len(log)+1,loss=float(value.detach()),norm=float(grad),
                            order='-'.join(map(str,ix.tolist()))))
        print(arm,k,epoch+1,len(log),np.mean([r['loss'] for r in log[-len(order):]]),flush=True)
    assert len(log)==EPOCHS*288//BS and all(torch.isfinite(p).all() for p in net.parameters())
    torch.save(net.state_dict(),d/'model.part')
    os.replace(d/'model.part',d/'model.pt')
    publish(d,'steps',log)
    publish(d,'receipt',[dict(arm=arm,seed=k,model=digest(d/'model.pt'),parent=ref['model'],source=pack['sig'],
        steps=len(log),parameters=sum(p.numel() for p in net.parameters()),samples=len(y),
        first_epoch=np.mean([r['loss'] for r in log[:len(order)]]),last_epoch=np.mean([r['loss'] for r in log[-len(order):]]),
        seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated(),trace=digest(d/'steps.csv'))])
    load(arm,k,'cpu')

@torch.inference_mode()
def check():
    pack=torch.load(PACK,weights_only=True,map_location='cpu',mmap=True)
    assert pack['sig']==checksum()
    cases=[r for r in read(SPEC) if r['role']=='diagnostic']
    assert len(cases)==56
    f={k:v[~pack['good']].cuda() for k,v in pack['x'].items()}
    y=pack['y'][~pack['good']]
    rows=[];receipts=[]
    for k in SEEDS:
        prev=None
        for arm in ARMS:
            net=load(arm,k)
            d=DATA/f'fit/{arm}_{k}'
            rec,=read(d/'receipt.csv')
            assert digest(d/'steps.csv')==rec['trace']
            order=[r['order'] for r in read(d/'steps.csv')]
            if prev is not None:assert prev==order
            prev=order
            receipts.append(rec)
            vals=[]
            for i in range(0,len(y),4):
                pred=net({name:v[i:i+4] for name,v in f.items()})
                vals.append(rank(pred,arm=='short').cpu())
            scores=torch.cat(vals)
            assert scores.isfinite().all() and (scores[:,0]==0).all()
            for i,r in enumerate(cases):
                a=int(scores[i].argmax())
                for h,step in enumerate([4,8]):
                    z=y[i,a,h]
                    oracle=(y[i,:,h,0]-y[i,:,h,1]).max()
                    rows.append(dict(scene=r['scene'],index=r['index'],arm=arm,seed=k,h=step,
                       choice=NAMES[a],predicted=float(scores[i,a]),valid=int(z[6]),correct=int(z[0]),harm=int(z[1]),
                       depth_gain_m=float(z[2]-z[3]),upper_local=int(oracle)))
    assert len(rows)==2016 and len(set(r['parameters'] for r in receipts))==1
    publish(PUB,'models',receipts)
    publish(PUB,'diagnostic',rows)
    print('checked',len(rows),len(receipts))

if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='check':check()
    else:
        torch.cuda.set_per_process_memory_fraction(.12)
        for k in SEEDS:train(sys.argv[1],k)
