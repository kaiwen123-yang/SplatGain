"""Supplemental readout and model audit for the two-pass decision policy."""
from pathlib import Path
import sys,os,torch
import numpy as np
from experiments.v3n_stream import SECOND
from experiments.v3n_train_review import ARMS,SEEDS,load
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish


def audit():
    rows=[]
    torch.set_num_threads(1)
    for a in ARMS:
        for k in SEEDS:
            net=load(a,k,'cpu')
            d=Path('fit')/f'{a}_{k}'
            log=read(d/'steps.csv')
            assert len(log)==864 and len(set((x['scene'],x['sample']) for x in log))==288
            assert np.isfinite([[float(x[q]) for q in ('value','review','interaction','norm')] for x in log]).all()
            rows.append(dict(arm=a,seed=k,params=sum(p.numel() for p in net.parameters()),steps=len(log),
                             model=digest(d/'model.pt'),trace=digest(d/'steps.csv')))
    assert len(set(v['params'] for v in rows))==1
    publish(Path(__file__).resolve().parents[1]/'results/v3n','review_models',rows)
    print(len(rows),rows[0]['params'],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='audit':audit()
    else:
        from experiments.v3n_render import score,metric
        net=metric()
        for key in SECOND:score(int(sys.argv[1]),key,net)
