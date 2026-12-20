"""Isolated post-registration dense-target controls. No new evaluation images for fit."""
from pathlib import Path
import os,sys,fcntl
import cv2,torch,numpy as np
from experiments.v3o_stream import run,SCENES,SEEDS
from experiments.v3o_dense_fit import load
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish

NAMES=('dense','densemlp')
JOBS=[(a,k) for k in SEEDS for a in NAMES]


def audit():
    torch.set_num_threads(1)
    r=[]
    for a,k in JOBS:
        net=load(a,k,'cpu')
        d=Path(f'fit/{a}_{k}')
        rows=read(d/'steps.csv')
        assert len(rows)==864 and len({(q['scene'],q['sample']) for q in rows})==288
        assert np.isfinite([[float(q[t]) for t in ('edit','review','norm')] for q in rows]).all()
        assert sum(x.numel() for x in net.parameters())==42845231
        r.append(dict(arm=a,seed=k,steps=len(rows),parameters=42845231,model=digest(d/'model.pt'),
                      trace=digest(d/'steps.csv')))
    publish(Path(__file__).resolve().parents[1]/'results/v3o','extra_models',r)
    print(len(r),len(r)*864,flush=True)


def work():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.028)
    for s in ('2_xyz','2_desk','3_long_office_household','1_room','1_xyz','1_desk','1_desk2'):
        for a,k in JOBS:
            dest=Path('maps')/s/f'{a}_{k}'
            if (dest/'done.json').exists():continue
            with open(f'locks/{s}_{a}_{k}','a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if not dest.exists():run(s,a,k)


def render(n):
    from experiments.v3o_render import score,metric
    net=metric()
    for a in NAMES:score(n,a,net)


if __name__=='__main__':
    if sys.argv[1]=='check':audit()
    elif sys.argv[1]=='map':work()
    else:render(int(sys.argv[1]))
