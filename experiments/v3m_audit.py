"""Verify teacher interventions and training receipts independently from final query scoring."""
import os,sys
from pathlib import Path
import numpy as np
import torch
from experiments.v3m_train import ARMS,SEEDS,TRAIN,STEPS,load
from experiments.v3m_labels import losses
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest

OUT=Path(__file__).resolve().parents[1]/'results/v3m'


def probes():
    rows=[]
    for s in TRAIN:
        d=Path('labels')/s
        refs=read(Path('cache')/s/'checked.csv')
        assert len(list(d.glob('*.pt')))==len(refs)==96
        buckets={h:[] for h in (1,2,4,8)}
        for r in refs:
            i=int(r['index'])
            q=torch.load(d/f'{i}.pt',weights_only=True)
            if q['uid']!=r['ids_sha'] or q['track']!=r['track_sha'] or q['future']!=sorted(set(q['future'])):
                raise ValueError('unfrozen data')
            assert min(q['future'])>i and q['h']==[k for k in buckets if k<=len(q['future'])]
            rest={(j,a) for j in q['sites'] for a in range(4) if q['features']['valid'][j,a]}
            for j,u,a,data in q['probes']:
                rest.remove((j,a))
                if not ((data>=0).all() and torch.isfinite(data).all() and q['ids'][j]==u):raise ValueError('bad branch')
                for h,fx in zip(q['h'],data.numpy(),strict=True):buckets[h].append(fx)
            if rest:raise ValueError('missing action')
        for h,vals in buckets.items():
            x=np.array(vals)
            y=losses(torch.from_numpy(x)).numpy()
            rows.append(dict(scene=s,h=h,probes=len(x),corrected=int(x[:,0].sum()),damaged=int(x[:,1].sum()),
                        both=int(((x[:,0]>0)&(x[:,1]>0)).sum()),improve_m=x[:,2].sum(),harm_m=x[:,3].sum(),
                        gain=y[:,0].sum(),loss=y[:,1].sum(),useful=int((y[:,0]>y[:,1]+1.e-5).sum()),
                        harmful=int((y[:,0]<y[:,1]-1.e-5).sum())))
    publish(OUT,'probes',rows)
    print(sum(r['probes'] for r in rows if r['h']==1),{k:sum(r[k] for r in rows) for k in ['probes','corrected','damaged','both','useful','harmful']})


def models():
    rows=[]
    for a in ARMS:
        for k in SEEDS:
            net=load(a,k,'cpu')
            p=Path('fit')/f'{a}_{k}'
            trace=read(p/'steps.csv')
            assert len(trace)==STEPS and len(set((r['scene'],r['sample']) for r in trace))==288
            assert np.isfinite([[float(r[q]) for q in ['select','action','channels','norm']] for r in trace]).all()
            rows.append(dict(arm=a,seed=k,steps=len(trace),parameters=sum(t.numel() for t in net.parameters()),
                             model=digest(p/'model.pt'),training=digest(p/'steps.csv')))
    assert len({r['parameters'] for r in rows})==1
    publish(OUT,'models',rows)
    print(len(rows),rows[0]['parameters'],len(rows)*STEPS)


if __name__=='__main__':
    torch.set_num_threads(1)
    dict(probes=probes,models=models)[sys.argv[1]]()
