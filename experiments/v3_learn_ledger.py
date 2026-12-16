"""Verify private model, recovery and data records; publish only numbers and hashes."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import torch

from experiments.s9_report import read,save
from splatgain.v3.tum import role
from splatgain.v3_learn_data import guard


def validate(path):
    def load(name):
        return torch.load(path/name,map_location='cpu',mmap=True,weights_only=True)
    weights = load('model.pt')
    resume = load('resume.pt')
    rows = read(path/'steps.csv')
    steps = weights['steps']
    if not weights['complete'] or len(rows)!=steps or len(resume['logs'])!=steps:
        raise ValueError('incomplete run')
    if any(weights[k]!=v for k,v in resume['config'].items()):
        raise ValueError('different recovery configuration')
    if set(weights['manifest'])!=set(weights['scenes']):
        raise ValueError('unexpected training manifest')
    digest = sha256()
    for scene,indices in weights['manifest'].items():
        guard(scene,True)
        if (indices!=sorted(set(indices)) or any(i%8 or role(i,40)!='sensor' for i in indices)):
            raise ValueError('invalid packet selection')
        digest.update(json.dumps([scene,indices]).encode())
    exposures = Counter()
    for j,(log,item) in enumerate(zip(resume['logs'],rows,strict=True),1):
        if (int(item['step'])!=j or log['step']!=j or item['scene']!=log['scene']
                or any(float(item[key])!=float(log[key]) for key in ('loss','agreement','grad_norm'))):
            raise ValueError('changed recovery log')
        exposures[item['scene']]+=1
    if set(exposures)!=set(weights['scenes']) or max(exposures.values())-min(exposures.values())>1:
        raise ValueError('unequal replay frequency')
    net = weights['model']
    hasher = sha256()
    if set(net)!=set(resume['model']):
        raise ValueError('mismatched saved tensor names')
    for name,param in net.items():
        if not torch.equal(param,resume['model'][name]) or not torch.isfinite(param).all():
            raise ValueError('nonfinite or unequal model at recovery')
        hasher.update(json.dumps([name,str(param.dtype),list(param.shape)]).encode())
        hasher.update(param.contiguous().reshape(-1).view(torch.uint8).numpy())
    slots = resume['optimizer']['state']
    if not slots or any(not 0<float(v['step'])<=steps for v in slots.values()):
        raise ValueError('optimizer step out of range')
    names = list(net)
    registered = resume['optimizer']['param_groups']
    if len(registered)!=1 or registered[0]['params']!=list(range(len(names))):
        raise ValueError('cannot map optimizer IDs to names')
    absent = [name for i,name in enumerate(names) if i not in slots]
    projected = weights['unroll']>1 and weights['route']!='no_history'
    if set(absent)!=(set() if projected else {'memory.weight','memory.bias'}):
        raise ValueError('unexpected frozen optimizer parameter')
    for i,slot in slots.items():
        if int(slot['step'])!=steps:
            raise ValueError('optimizer step mismatch')
        for key in ('exp_avg','exp_avg_sq'):
            v = slot[key]
            if v.shape!=net[names[i]].shape or not torch.isfinite(v).all():
                raise ValueError('invalid moment')
        if (slot['exp_avg_sq']<0).any():
            raise ValueError('invalid Adam variance')
    cfg = weights['network']
    timed = path.with_suffix('.log')
    matches = [s.split() for s in timed.read_text().splitlines() if s.startswith('complete ')]
    if not matches:
        raise ValueError('missing process completion')
    count = sum(p.numel() for p in net.values())
    if count!=int(matches[-1][1]):
        raise ValueError('parameter count mismatch')
    return dict(name=path.name,encoder=cfg['kind'],route=weights['route'],seed=weights['seed'],
                depth=cfg['depth'],width=cfg['width'],heads=cfg['heads'],parameters=count,
                tokens=weights['tokens'],unroll=weights['unroll'],teacher_steps=weights['adam_steps'],
                lr=weights['lr'],steps=steps,scenes=' '.join(weights['scenes']),
                steps_per_sequence=min(exposures.values()),
                windows=sum(len(v) for v in weights['manifest'].values()),
                manifest_sha=digest.hexdigest(),model_sha=hasher.hexdigest(),
                saved_tensors=len(net),optimizer_slots=len(slots),
                missing_slots=' '.join(absent),recurrent_projection=int(projected),
                optimizer_max_step=int(max(float(v['step']) for v in slots.values())),
                allocated_peak_bytes=int(matches[-1][2]),
                concurrent_fit_s=float(matches[-1][3]))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    records = []
    for group in args.source:
        for f in sorted(group.glob('*/model.pt')):
            log = validate(f.parent)
            print(group.name,log['name'],log['steps'],log['model_sha'][:12],flush=True)
            records.append(dict(group=group.name,**log))
    if len({r['model_sha'] for r in records})!=len(records):
        raise ValueError('identical trained checkpoints')
    save(args.output,records)
