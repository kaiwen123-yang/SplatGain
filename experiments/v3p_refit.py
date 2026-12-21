"""Equal supplementary updates on the same pool of learned-policy states for both architectures."""
from pathlib import Path
from contextlib import contextmanager
import sys,os,json
import numpy as np
import torch,cv2
from experiments import v3p_stream as stream
from experiments.v3p_train import Joint,SEEDS,TRAIN,atomic,stack_rows,transfer,tensor_map,example,table,objective,load
from experiments.v3p_protocol import DATA,PUB,publish,read,digest
from experiments.v3p_eval import run as score_main

NAMES=('revisit','revisitmlp')
XGRID=[(a,k) for k in SEEDS for a in NAMES]
ORIG=dict(zip(NAMES,['coupled','mlp']))
STEPS=576


def source(seed):
    records=[]
    for name in ('coupled','mlp'):
        for s in TRAIN:
            d=DATA/f'revisit/{name}_{seed}/{s}'
            files=sorted(d.glob('*.pt'),key=lambda x:int(x.stem))
            assert len(files)==24
            for p in files:
                item=torch.load(p,weights_only=True,map_location='cpu')
                m=item['meta']
                assert (m['scene'],m['arm'],m['seed'],m['role'])==(s,name,seed,'revisit')
                assert all(m['index']<x for x in item['future']) and len(item['future'])==8
                records.append(example(item,'coupled'))
    assert len(records)==144
    return records


def train(a,k):
    original=ORIG[a]
    path=DATA/f'fit/{a}_{k}'
    path.mkdir(exist_ok=True)
    if (path/'model.pt').exists():return
    torch.manual_seed(k)
    net=load(original,k,'cuda').train()
    shared=source(k)
    rows=stack_rows(table('coupled')+shared)
    opt=torch.optim.AdamW(net.parameters(),lr=8.e-6,weight_decay=.01,capturable=True,fused=True)
    sequence=np.random.default_rng(1811+k).permutation(np.r_[np.arange(288),np.arange(288,432),np.arange(288,432)])
    log=[]
    graph=None
    def step():
        opt.zero_grad(set_to_none=True)
        value,parts=objective(net,**buffer)
        value.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return torch.cat([parts,norm[None]])
    for i,j in enumerate(sequence):
        current=tensor_map(lambda x:x[int(j)],rows)
        if graph is None:
            buffer=tensor_map(torch.clone,current)
            if i<4:result=step()
            else:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):result=step()
                graph.replay()
        else:
            transfer(buffer,current)
            graph.replay()
        vals=result.tolist()
        assert np.isfinite(vals).all()
        log.append(dict(step=i+1,item=int(j),proposal=vals[0],review=vals[1],reg=vals[2],norm=vals[3]))
        if not i%96:print(a,k,i+1,vals,flush=True)
    publish(path,'steps',log)
    cfg=dict(network=net.cfg,arm=a,seed=k,steps=STEPS,parent=digest(DATA/f'fit/{original}_{k}/model.pt'),
             source=digest(Path('src/splatgain/v3p_learn.py')),trainer=digest(Path(__file__)))
    atomic(dict(cfg=cfg,state=net.state_dict()),path/'model.pt')
    weights(a,k,'cpu')
    print('done',a,k,flush=True)


def weights(a,k,device='cuda'):
    f=DATA/f'fit/{a}_{k}/model.pt'
    obj=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
    c=obj['cfg']
    assert c['steps']==STEPS and c['arm']==a and c['seed']==k and c['network']['arm']==ORIG[a]
    assert c['source']==digest(Path('src/splatgain/v3p_learn.py')) and c['trainer']==digest(Path(__file__))
    net=Joint(**c['network'])
    net.load_state_dict(obj['state'])
    return net.eval().to(device),digest(f)


@contextmanager
def supplied():
    # Separate processes only. The proposed and reviewed actions still use the original writer.
    original=stream.model
    try:
        stream.model=weights
        yield
    finally:stream.model=original


def verify():
    rows=[]
    for k in SEEDS:
        paired=None
        for a in NAMES:
            model,sha=weights(a,k,'cpu')
            d=DATA/f'fit/{a}_{k}'
            trace=read(d/'steps.csv')
            order=[int(t['item']) for t in trace]
            assert len(order)==STEPS and len(set(order))==432
            assert all(torch.isfinite(v).all() for v in model.parameters())
            assert paired is None or paired==order
            paired=order
            rows.append(dict(arm=a,seed=k,steps=len(trace),model=sha,parent=digest(DATA/f'fit/{ORIG[a]}_{k}/model.pt'),
                     trace=digest(d/'steps.csv'),parameters=sum(t.numel() for t in model.parameters())))
    publish(PUB,'refit_models',rows)
    print('models checked',len(rows))


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    mode=sys.argv[1]
    if mode=='verify':verify()
    elif mode=='map':
        with supplied():
            stream.GRID=XGRID
            stream.key=lambda a:a
            stream.worker()
    elif mode=='score':
        from experiments import v3p_eval as scorer
        scorer.REF=[]
        scorer.GRID=XGRID
        scorer.run(int(sys.argv[2]),3)
    else:
        a,k=mode.split('_')
        torch.cuda.set_per_process_memory_fraction(.064)
        with torch.cuda.stream(torch.cuda.Stream()):train(a,int(k))
