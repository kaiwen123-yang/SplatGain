"""One intervention per unmodified SeedMap prefix. Same site IDs for every arm.

Input and writes are sealed to private local snapshots in stage one. Only
stage two opens the held-out query data for repair/harm scoring.
"""
import argparse
from copy import copy
from dataclasses import replace
import hashlib
from pathlib import Path
import re

import torch

from experiments.s8_joint import setup
from experiments.s9_report import save, read
from experiments.v3_learn_eval import load
from experiments.v3_map_seed import arrays, evaluate, queries
from splatgain.seedmap import SeedMap
from splatgain.tiled import Tiled
from splatgain.v3.tum import pairs, role
from splatgain.v3_learn_data import (DEV, move, packet, sensor_stream, write)
from splatgain.v3_learn_fit import solve, verify_action


def sealed(args):
    scene = args.scene
    models = {}
    for pair in args.checkpoint:
        label,path = pair.split('=',1)
        if (not re.fullmatch('[a-zA-Z0-9_]+',label) or label in models
                or label in ('seed','analytic','adam','lm')):
            raise ValueError('invalid or duplicate model label')
        model,route,tokens = load(Path(path),args.device)
        if tokens!=args.tokens:
            raise ValueError('matched training and evaluation sizes required')
        models[label] = model,route
    root = args.root/('rgbd_dataset_freiburg'+scene)
    count = len(pairs(root)[0])
    model = SeedMap(max_additions=3072)
    older,old,rows = None,None,[]
    for i,view in sensor_stream(args.root,scene,args.track,train=False):
        if view is None:
            raise ValueError(f'missing controlled prefix at {i}')
        trial = copy(model)
        trial.update(view)
        if i+7<count and role(i+7,40)=='query':
            x = move(packet(model,trial,view,old,sites=(args.tokens-1)//5),args.device)
            candidates = hashlib.sha256(x['ids'].cpu().numpy().tobytes()).hexdigest()
            key = dict(scene=scene,query=i+7,write_index=i,proposal_sha=candidates,
                       input_sha=trial.fingerprint,sites=len(x['ids']))
            extra = {}
            if args.decompose:
                from splatgain.v3_learn_data import visibility, packed
                older_view = move(visibility(packed(trial.field),x['ids'].cpu().numpy(),older),args.device)
                for label in args.decompose:
                    if label not in models:
                        raise ValueError('decomposition requires the corresponding checkpoint')
                    for suffix in ('continuous','structure','no_pose','verified'):
                        code = f'{label}__{suffix}'
                        if code in models:
                            raise ValueError('duplicate arm name')
                        extra[code] = label,suffix
            fixed = {}
            for name in ['seed','analytic','adam','lm',*models,*extra]:
                with torch.no_grad():
                    if name=='seed':
                        result,stats = trial,dict(keep=len(x['p']),edited=0,drop=0,
                                                split=0,rejected_birth=0)
                    else:
                        if name in models:
                            net,route = models[name]
                            update = net(x,args.tokens,route)
                            fixed[name] = update
                        elif name in extra:
                            key_model,suffix = extra[name]
                            full = fixed[key_model]
                            if suffix=='continuous':
                                # Preserve the active identities; hold all drops
                                # and use the parent's update without splitting.
                                a = full.logits.argmax(1)
                                keep_shape = ((a==1)|(a==3)).long()
                                logits = torch.nn.functional.one_hot(keep_shape,4).to(full.logits)
                                update = replace(full,logits=logits)
                            elif suffix=='structure':
                                update = replace(full,delta=full.delta*0,pose=full.pose*0)
                            elif suffix=='no_pose':
                                update = replace(full,pose=full.pose*0)
                            else:
                                update,_ = verify_action(x,full,older_view)
                        else:
                            update = solve(x,name,args.adam_steps)
                        result,_,stats = write(trial,x,update)
                result.save(args.folder/f'{i+7}_{name}.npz')
                rows.append(dict(**key,arm=name,output_sha=result.fingerprint,**stats))
            print(scene,i,'sealed',len(rows),flush=True)
        older,old,model = old,view,trial
    save(args.folder/'writes.csv',rows)


def score(args):
    rows = read(args.folder/'writes.csv')
    root = args.root/('rgbd_dataset_freiburg'+args.scene)
    engine = Tiled(args.device,build_dir='work/learn/build')
    scores = []
    for i,query in queries(root,pairs(root)[0]):
        selected = [r for r in rows if int(r['query'])==i]
        if (not selected or selected[0]['arm']!='seed'
                or {r['scene'] for r in selected}!={args.scene}
                or len({(r['proposal_sha'],r['input_sha']) for r in selected})!=1):
            raise ValueError('frozen protocol broken')
        if query.pose is None:
            raise ValueError(f'missing reference at {i}')
        reference = None
        for row in selected:
            name = row['arm']
            m = SeedMap.load(args.folder/f'{i}_{name}.npz')
            if m.fingerprint!=row['output_sha']:
                raise ValueError('snapshot mismatch')
            stats,labels = evaluate(engine,arrays(m),query,reference)
            if reference is None:
                base = stats
                reference = labels
            if stats['all_ok2']-base['all_ok2']!=stats['repairs2']-stats['harms2']:
                raise ValueError('repair balance mismatch')
            scores.append(dict(**row,**stats))
    if len(scores)!=len(rows):
        raise ValueError('incomplete scoring')
    save(args.folder/'scores.csv',scores)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','score','both'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scene',choices=DEV,required=True)
    p.add_argument('--track',type=Path)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--checkpoint',action='append',default=[])
    p.add_argument('--decompose',action='append',default=[])
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--adam-steps',type=int,default=8)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = p.parse_args()
    setup()
    if args.stage!='score':
        if not args.track:
            p.error('sealing needs an autonomous track')
        args.folder.mkdir(exist_ok=False,parents=True)
        sealed(args)
    if args.stage!='seal':
        score(args)
