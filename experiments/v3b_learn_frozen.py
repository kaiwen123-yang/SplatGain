"""Profile a fixed candidate set. Seal before opening any future or query image."""
from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.s8_joint import setup
from experiments.s9_report import save,read
from experiments.v3_map_seed import checkpoint,queries
from experiments.v3_learn_train import atomic
from experiments.v3b_learn_run import decide,readout,compare_reference
from splatgain.seedmap import SeedMap
from splatgain.tiled import Tiled
from splatgain.v3.tum import pairs, role
from splatgain.v3_learn_data import (DEV,guard,move,packet,packed,sensor_stream,
                                     visibility,write)
from splatgain.v3b_learn import load,hypotheses,witness,support


def plans(args):
    arms = {name:(None,name,'full',0) for name in ('analytic','adam','lm')}
    for seed in (11,29,47):
        for arm in ('geo','plain','mlp','short','no_history','wrong_visibility'):
            label = f'{arm}_{seed}'
            model = load(args.fit/label/'model.pt',args.device)
            arms[label] = (model,arm,'full',seed)
            if arm=='geo':
                for policy in ('no_pose','force_pose','no_split','no_wait','immediate'):
                    arms[f'{label}_{policy}'] = (model,arm,policy,seed)
    return arms


def evaluate_proposals(arms,x):
    data = {}
    fields = ('delta','pose','logits','joint','gains','propagation','regret','camera_gain',
              'defer','pending')
    with torch.no_grad():
        for name,(net,kind,policy,seed) in arms.items():
            out = decide(x,net,kind,policy)
            packet = {key:getattr(out,key).detach().cpu() for key in fields}
            if net is not None:
                packet.update(raw_pose=out.raw_pose.cpu(),prediction=out.prediction.cpu())
            data[name] = dict(data=packet,kind=kind,policy=policy,seed=seed)
    return data


def seal(a):
    if (a.folder/'manifest.csv').exists():
        raise FileExistsError('existing receipt; choose a fresh output directory')
    arms = plans(a)
    root = a.root/('rgbd_dataset_freiburg'+a.scene)
    packets,_ = pairs(root)
    old,model,log = None,SeedMap(max_additions=3072),[]
    for i,v in sensor_stream(a.root,a.scene,a.track,train=False):
        if v is None:
            raise ValueError('a frozen test requires a reference trajectory with all keyframes')
        trial = copy(model)
        trial.update(v)
        if i+7<len(packets) and role(i+7,40)=='query':
            x = packet(model,trial,v,old,sites=204)
            receipt = evaluate_proposals(arms,move(x,a.device))
            ids = sha256(x['ids'].numpy().tobytes()).hexdigest()
            checkpoint(a.folder/f'map_{i}.npz',trial)
            atomic(dict(x=x,arms=receipt),a.folder/f'proposals_{i}.pt')
            log.append(dict(scene=a.scene,index=i,query=i+7,sites=len(x['ids']),
                            proposals=len(receipt),ids_sha=ids,input_sha=trial.fingerprint))
            print('sealed',a.scene,i,len(receipt),flush=True)
        old,model = v,trial
    save(a.folder/'manifest.csv',log)


def inputs(a,row):
    i = int(row['index'])
    m = SeedMap.load(a.folder/f'map_{i}.npz')
    d = torch.load(a.folder/f'proposals_{i}.pt',weights_only=True,map_location='cpu')
    if (m.fingerprint!=row['input_sha'] or len(d['arms'])!=int(row['proposals']) or
            sha256(d['x']['ids'].numpy().tobytes()).hexdigest()!=row['ids_sha']):
        raise ValueError('sealed source changed')
    return m,d['x'],d['arms']


def measure(a):
    """Read an independent sensor stream only after the policy has sealed all writes."""
    observations = dict(sensor_stream(a.root,a.scene,a.track,train=False))
    metrics = []
    for row in read(a.folder/'manifest.csv'):
        i = int(row['index'])
        m,x,arms = inputs(a,row)
        p = packed(m.field)
        uid = x['ids'].numpy()
        horizons = [(h,visibility(p,uid,observations[i+8*h]))
                    for h in (1,2,4) if observations.get(i+8*h) is not None]
        for name,rec in arms.items():
            if rec['policy']!='full' or not rec['seed']:
                continue
            b = SimpleNamespace(**rec['data'])
            params = hypotheses(x,b.delta,b.raw_pose)
            seen,values = [],[]
            for _,view in horizons:
                seen.append(support(view))
                values.append(witness(*params,view))
            if not seen:
                continue
            seen = torch.stack(seen,1)
            values = torch.stack(values,1)
            valid = seen.any(1)
            gain = (values*seen[...,None]).sum(1)/seen.sum(1).clamp_min(1)[:,None]
            used = valid.float()
            target = ((gain[:,3]-gain[:,0])*used).sum()/used.sum().clamp_min(1)
            split_diff = (gain[:,2]-gain[:,0])-(b.prediction[:,2]-b.prediction[:,0])
            direction = b.camera_gain>0
            choice = b.logits.argmax(1)
            # The outer split quota, when active, converts excess splits into edits.
            ids = (choice==3).nonzero().flatten()
            if len(ids)>a.budget:
                margin = b.logits[:,3]-b.logits[:,:3].amax(1)
                idx = torch.argsort(margin[ids],descending=True,stable=True)
                choice[ids[idx[a.budget:]]] = 1
            columns = torch.tensor([0,3,1,4] if bool(direction) else [0,0,1,2])
            deployed = gain.gather(1,columns[choice,None]).flatten()*(choice>0)
            metrics.append(dict(scene=a.scene,index=i,method=rec['kind'],seed=rec['seed'],
                     horizons=len(horizons),sites=len(used),valid=int(valid.sum()),
                     camera_hat=float(b.camera_gain),camera_true=float(target),
                     camera_taken=int(direction),camera_accepted_gain=float(target*direction),
                     camera_error=abs(float(target-b.camera_gain)),
                     camera_sign=int(bool(direction)==bool(target>0)),
                     split_residual_abs=float((split_diff.abs()*used).sum()),
                     committed_gain=float((deployed*used).sum()),ids_sha=row['ids_sha']))
    save(a.folder/'forecast.csv',metrics)


def render(a):
    manifest = {int(r['query']):r for r in read(a.folder/'manifest.csv')}
    root = a.root/('rgbd_dataset_freiburg'+a.scene)
    engine = Tiled(a.device,build_dir='work/learn/render')
    scores = []
    for i,q in queries(root,pairs(root)[0]):
        row = manifest[i]
        m,x,arms = inputs(a,row)
        reference = {}
        path = a.folder/f'query_{i}.csv'
        if path.exists():
            recorded = read(path)
            if any(e['input_sha']!=row['input_sha'] for e in recorded):
                raise ValueError('snapshot mismatch')
            scores.extend(recorded)
            continue
        local = []
        for name in ['seed',*arms]:
            if name=='seed':
                model = m
                meta = dict(method='seed',seed=0,policy='full',keep=204,edited=0,
                            split=0,drop=0,rejected_birth=0,wait=0,camera=0)
            else:
                rec = arms[name]
                out = SimpleNamespace(**rec['data'])
                model,_,stats = write(m,x,out,max_splits=a.budget)
                meta = dict(method=rec['kind'],seed=rec['seed'],policy=rec['policy'],
                            wait=int(out.defer.sum()),camera=int(out.pose.norm()>0),**stats)
            out_sha = model.fingerprint
            for method in ('raw','bounded'):
                if q.pose is None:
                    raise ValueError('missing held view; keep this sequence separately')
                values,z = readout(engine,model,q,method=='bounded')
                if name=='seed':
                    reference[method] = z
                compare_reference(values,z,reference[method],q)
                local.append(dict(**row,arm=name,readout=method,points=len(model.counts),
                                  output_sha=out_sha,**meta,**values))
        temp = path.with_suffix('.tmp')
        if temp.exists():
            temp.rename(temp.with_suffix(f'.partial{temp.stat().st_mtime_ns}'))
        save(temp,local)
        temp.replace(path)
        scores.extend(local)
        print('scored',a.scene,i,len(scores),flush=True)
    save(a.folder/'scores.csv',scores)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','measure','render'))
    p.add_argument('--scene',choices=DEV,required=True)
    p.add_argument('--root',type=Path,default=Path('../data/tum'))
    p.add_argument('--track',type=Path,required=True)
    p.add_argument('--fit',type=Path,default=Path('work/learn/fit'))
    p.add_argument('--budget',type=int,default=16)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    setup()
    dict(seal=seal,measure=measure,render=render)[args.stage](args)
