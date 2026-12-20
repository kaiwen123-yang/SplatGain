"""Audit the raw four-way intervention, training exposures and action budgets."""
from pathlib import Path
import sys,os
from collections import Counter
import numpy as np
import torch
from experiments.v3n_train import TRAIN,SEEDS,STEPS,load,ARMS
from experiments.v3m_labels import losses
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish

OUT=Path(__file__).resolve().parents[1]/'results/v3n'


def factorial():
    values=[]
    for scene in TRAIN:
        rows=read(Path('cache')/scene/'checked.csv')
        series={h:[] for h in [1,2,4,8]}
        for r in rows:
            i=int(r['index'])
            item=torch.load(Path('labels')/scene/f'{i}.pt',map_location='cpu',weights_only=True)
            assert item['index']==i and item['track']==r['track_sha'] and min(item['clock'])>i
            assert len(item['ids'].unique())==204 and len(item['probes'])==6
            for j,a,z in item['probes']:
                u,v=item['sources'][j].tolist()
                assert u>=0 and v>=0 and u!=v and item['features']['valid'][j,a]
                assert z.shape==(3,len(item['h']),7) and torch.isfinite(z).all()
                assert torch.equal(z[:, :, 6],z[0:1,:,6].expand_as(z[:,:,6]))
                utility=losses(z)
                for h,channels,f in zip(item['h'],utility.transpose(0,1),z.transpose(0,1),strict=True):
                    x,y,b=(channels[:,0]-channels[:,1]).numpy()
                    series[h].append((x,y,b,b-x-y,f[2,0].item(),f[2,1].item()))
        for h,A in series.items():
            x,y,j,d,c,b=np.array(A).T
            values.append(dict(scene=scene,h=h,tests=len(j),nonadditive=int((abs(d)>1e-5).sum()),
                     sign_reversal=int(((x+y)*j<-1.e-8).sum()),both_correct_harm=int(((c>0)&(b>0)).sum()),
                     corrected=int(c.sum()),damaged=int(b.sum()),abs_net=abs(j).sum(),abs_interaction=abs(d).sum()))
    publish(OUT,'interactions',values)
    print({k:sum(r[k] for r in values) for k in list(values[0])[2:]},flush=True)


def models():
    rows=[]
    for a in ARMS:
        for k in SEEDS:
            net=load(a,k,'cpu')
            folder=Path('fit')/f'{a}_{k}'
            log=read(folder/'steps.csv')
            assert len(log)==STEPS and len(set((v['scene'],v['sample']) for v in log))==288
            assert np.isfinite([[float(v[q]) for q in ('value','components','interaction','norm')] for v in log]).all()
            rows.append(dict(arm=a,seed=k,params=sum(t.numel() for t in net.parameters()),steps=len(log),
                             model=digest(folder/'model.pt'),trace=digest(folder/'steps.csv')))
    assert len(set(r['params'] for r in rows))==1
    publish(OUT,'models',rows)
    print(len(rows),rows[0]['params'],sum(r['steps'] for r in rows),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    dict(factorial=factorial,models=models)[sys.argv[1]]()
