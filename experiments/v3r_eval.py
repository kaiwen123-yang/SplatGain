"""Use the v3p evaluator, the same query hashes and paired pixel support."""
from pathlib import Path
import sys,time,os
import torch
from experiments.v3p_eval import mask
from experiments.v3q_protocol import DATA,SCENES,read
from experiments.v3r_controls import REF,directory,metric,evaluate
from splatgain.v3r_policy import JOBS

SHOW=('ttt','ddd','mmm')
LOG=Path(os.environ['BASE'])/'log'


def run(slot,n):
    net=metric()
    tasks=[(s,a,k) for a,k in REF+JOBS for s in SCENES][slot::n]
    while tasks:
        missing=[]
        for s,a,k in tasks:
            d=DATA/f'scores/{s}/{a}_{k}'
            source=directory(s,a,k) if (a,k) in REF else DATA/f'maps/{s}/{a}_{k}'
            if (a,k) not in REF and not (source/'done.json').exists():
                missing.append((s,a,k));continue
            if not (d/'summary.csv').exists():
                assert (a,k) not in REF
                d.mkdir(exist_ok=True,parents=True)
                evaluate(s,a,k,source,d,net,save_views=a in SHOW and k in (0,11))
            result,=read(d/'summary.csv')
            original,=read(DATA/f'scores/{s}/joint_11/summary.csv')
            assert all(result[j]==original[j] for j in ('queries','track','gsplat','writes','planned','views','valid'))
            if not (d/'correct.bin').exists():mask(s,source,d)
            print(s,a,k,'scored',flush=True)
        if missing:
            complete=all((LOG/f'sgr_map_{i}.exit').exists() for i in range(1,15))
            if complete:
                for s,a,k in missing:
                    if not (DATA/f'maps/{s}/{a}_{k}/done.json').exists():raise ValueError((s,a,k))
            time.sleep(6)
        tasks=missing


if __name__=='__main__':
    torch.set_num_threads(1)
    run(int(sys.argv[1]),int(sys.argv[2]))
