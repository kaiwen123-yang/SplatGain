"""Verify training clocks, model authenticity, matched branch totals and objective alignment."""
from pathlib import Path
import torch
import numpy as np
from experiments.v3k_train import load,STEPS,SEEDS,ARMS
from experiments.v3h_learn_train import order,TRAIN
from experiments.v3h_learn_report import file_sha
from experiments.v3h_stream_report import read,publish


def run():
    torch.set_num_threads(1)
    models=[]
    for arm in ARMS:
        rows=read(Path(f'output/forks_{arm}.csv'))
        if (sum(int(r['prefixes']) for r in rows)!=288 or
                any(int(r['edits'])!=64*int(r['branches']) for r in rows)):
            raise ValueError('missing forks')
        for seed in SEEDS:
            net=load(arm,seed,'cpu')
            root=Path('fit')/f'{arm}_{seed}'
            curve=read(root/'steps.csv')
            if (len(curve)!=STEPS or not all(torch.isfinite(v).all() for v in net.parameters())):
                raise ValueError('incomplete')
            for i,r in enumerate(curve):
                s,j=order(seed,i)
                if (r['scene']!=TRAIN[s] or int(r['sample'])!=j or int(r['step'])!=i+1 or
                    not np.isfinite([float(r[k]) for k in ('select','action','norm')]).all()):
                    raise ValueError('invalid trace')
            models.append(dict(arm=arm,seed=seed,steps=STEPS,params=sum(x.numel() for x in net.parameters()),
                seen=sum(int(r['sites']) for r in rows),model=file_sha(root/'model.pt'),trace=file_sha(root/'steps.csv')))
    if len(set(r['params'] for r in models))!=1:raise ValueError('capacity mismatch')
    publish(Path('output'),'models',models)
    print(len(models),models[0]['params'],sum(r['steps'] for r in models),flush=True)


if __name__=='__main__':run()
