"""Evaluate the actual teacher targets at sampled sites without a trained network."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.s9_report import save
from experiments.v3_learn_train import checked,files,teacher_path
from splatgain.v3_learn import edit
from splatgain.v3_learn_data import TRAIN, select, subset
from splatgain.v3_learn_fit import corrupted, costs, objective


def replay(args):
    rows = []
    bank = []
    for scene in args.scenes:
        data = []
        for p in files(args,scene):
            x = checked(p)
            y = torch.load(teacher_path(args,p),weights_only=True,map_location='cpu')
            if x['source']!=y['source'] or x['indices']!=y['indices']:
                raise ValueError('teacher mismatch')
            data.append(dict(x=x['sensor'],y=x['supervision'],ref=y['adam']))
        bank.append(data)
    for seed in args.seeds:
        for j in range(args.steps):
            rng = np.random.default_rng([seed,j])
            which = j%len(bank)
            item = bank[which][int(rng.integers(args.samples))]
            ids = select(len(item['x']['p']),args.tokens,float(rng.random()))
            sample = subset(item,ids)
            mode = ('clean','clean','mid','wrong')[int(rng.integers(4))]
            x,teacher = corrupted(sample['x'],sample['ref'],mode)
            p = x['p']
            q = edit(p,teacher)
            labels = costs(p,q,objective(x)+[(1.,sample['y'])])
            now = costs(p,q,objective(x)).argmin(1)
            target = labels.argmin(1)
            gap = torch.diff(labels.topk(2,largest=False).values,dim=1).flatten()
            for born in (0,1):
                use = x['meta'][:,0]==born
                keep,edit_count,drop,split = torch.bincount(target[use],minlength=4).tolist()
                rows.append(dict(seed=seed,step=j+1,state=mode,scene=args.scenes[which],born=born,
                                 sites=int(use.sum()),keep=keep,edited=edit_count,drop=drop,
                                 split=split,future_changed=int((use&(now!=target)).sum()),
                                 small_margin=int((use&(gap<=.001)).sum())))
    save(args.output,rows)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',choices=TRAIN,required=True)
    p.add_argument('--samples',type=int,default=96)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,29,47])
    p.add_argument('--steps',type=int,default=384)
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--adam-steps',type=int,default=8)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    a.route = 'full'
    torch.set_num_threads(1)
    with torch.no_grad():
        replay(a)
