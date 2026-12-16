"""Causal, mixed-sequence training of delayed structural returns with exact resume."""
from argparse import ArgumentParser
import csv
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.s8_joint import setup
from experiments.s9_report import read
from experiments.v3_learn_train import atomic,clone_input,copy_input
from splatgain.seedmap import SeedMap
from splatgain.v3.tum import role
from splatgain.v3_learn_data import TRAIN,guard,move,sensor_stream,write
from splatgain.v3_learn import edit
from splatgain.v3b_learn import (DelayedOperator,cost,hypotheses,signed,
                                 support,witness,composite)


def labels(x,out,future):
    """Current action vs a delayed check and the option to undo.

    Each future is a different reprojected sensor keyframe, never a query.
    The short and long axes are 1, 2 and 4 subsequent accepted keyframes.
    """
    p,q,r = hypotheses(x,out.delta.detach(),out.raw_pose.detach())
    effect = torch.stack([witness(p,q,r,v) for v in future],1)
    valid = torch.stack([support(v) for v in future],1)
    weight = valid.to(p.dtype)
    values = effect*weight[...,None]
    gain = values.sum(1)/weight.sum(1,keepdim=True).clamp_min(1)
    tail = values[:,1:].sum(1)/weight[:,1:].sum(1,keepdim=True).clamp_min(1)
    known = valid[:,0] & valid[:,1:].any(1)
    fee = torch.stack([p.new_full((),v) for v in (.1,.8,.5,.1,.5)])
    # Re-evaluate after one keyframe. A deferred candidate earns only the
    # remaining horizon and only if its fresh witness would have accepted it.
    wait = (values[:,0]>fee).to(p.dtype)*(2./3.)*(tail-fee)
    regret = (-tail).relu()
    return gain,wait,regret,valid.any(1),known


def masked_mean(x,mask):
    return (x*mask.to(x)).sum()/mask.sum().clamp_min(1)


def objective(net,row,route,mode):
    x = row['x']
    out = net(x,1024,route)
    future = [row['y1'],row['y2'],row['y4']]
    if mode=='short':
        empty = dict(future[0],inside=torch.zeros_like(future[0]['inside']))
        future = [future[0],empty,empty]
    with torch.no_grad():
        target,wait,harm,seen,known = labels(x,out,future)
    forecast,delay,risk = out.prediction.split(5,-1)
    def score(a,b,mask):
        err = F.smooth_l1_loss(signed(a),signed(b),reduction='none').mean(1)
        return masked_mean(err,mask)
    regression = score(forecast,target,seen)
    holding = score(delay,wait,known)
    reversal = score(risk,harm,known)
    cam = masked_mean(target[:,3]-target[:,0],seen)
    calibration = F.smooth_l1_loss(out.camera_gain,cam,beta=.02)
    distill = F.smooth_l1_loss(out.delta,row['teacher'])
    # Direct optical supervision backpropagates through the current proposal.
    _,q,r = hypotheses(x,out.delta,out.raw_pose)
    active = future[:1] if mode=='short' else future
    direct = sum(masked_mean(cost(composite(r,v)[0],v),support(v))
                 for v in active)/len(active)
    loss = regression+.65*holding+.35*reversal+.15*calibration+.65*distill+.003*direct
    values = torch.stack((loss,regression,holding,reversal,calibration,distill,direct,
                          out.camera_gain,cam,seen.sum(),known.sum(),out.defer.sum(),
                          (out.logits.argmax(1)==3).sum()))
    return loss,values.detach(),out


def data(a,route):
    store,manifest = [],[]
    for scene in TRAIN:
        guard(scene,True)
        path = a.cache/scene
        listing = read(path/'checked.csv')
        if len(listing)!=96:
            raise ValueError('expected 96 registered packets per sequence')
        manifest.append(sha256((path/'checked.csv').read_bytes()).hexdigest())
        cases = []
        for line in listing:
            index = int(line['index'])
            row = torch.load(path/f'{index:06d}.pt',map_location='cpu',weights_only=True)
            times = [row['prior'],row['index'],*row['stamps']]
            x = row['sensor']
            if (times!=sorted(set(times)) or row['scene']!=scene or row['index']!=index or
                    any(i%8 or role(i,40)!='sensor' for i in times)
                    or row['source']!=line['track_sha'] or len(x['p'])!=204
                    or sha256(x['ids'].numpy().tobytes()).hexdigest()!=line['ids_sha']):
                raise ValueError('scene, site or time split mismatch')
            if any(v['inside'].any() for v in row['future'][len(row['stamps']):]):
                raise ValueError('unobserved tail marked valid')
            teacher = row['teacher']['cur' if route=='no_history' else 'both']
            one,two,four = row['future']
            cases.append(move(dict(x=x,y1=one,y2=two,y4=four,teacher=teacher),a.device))
        store.append(cases)
    return store,manifest


def initialize(a):
    route = a.arm if a.arm in ('no_history','wrong_visibility') else 'full'
    kind = a.arm if a.arm in ('geo','plain','mlp') else 'geo'
    src = a.pretrained/f'{kind}_{a.seed}'/'model.pt'
    prev = torch.load(src,map_location='cpu',mmap=True,weights_only=True)
    if (prev['scenes']!=list(TRAIN) or not prev['complete'] or prev['steps']!=576
            or prev['tokens']!=1024 or prev['seed']!=a.seed or prev['network']['kind']!=kind):
        raise ValueError('wrong initial checkpoint')
    torch.manual_seed(a.seed)
    net = DelayedOperator(prev['network'])
    net.encoder.load_state_dict(prev['model'])
    net = net.to(a.device).train()
    optimizer = torch.optim.AdamW([dict(params=net.encoder.parameters(),lr=1e-5),
                                   dict(params=net.calibrate.parameters(),lr=8e-4)],
                                  weight_decay=.01,capturable=True,fused=True)
    return net,optimizer,route


def train(a):
    net,opt,route = initialize(a)
    rows,manifest = data(a,route)
    folder = a.folder
    folder.mkdir(parents=True,exist_ok=True)
    config = dict(format='delayed-v1',network=net.config,tokens=1024,route=route,arm=a.arm,
                  seed=a.seed,steps=a.steps,scenes=list(TRAIN),manifest=manifest,source_steps=576)
    resume,model = folder/'resume.pt',folder/'model.pt'
    if model.exists():
        raise FileExistsError('already complete')
    logs = []
    if resume.exists():
        state = torch.load(resume,map_location='cpu',weights_only=True)
        if state['config']!=config:
            raise ValueError('incompatible resume')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        logs=state['logs']
        del state
    start = perf_counter()
    def step():
        opt.zero_grad(set_to_none=True)
        loss,values,out = objective(net,buf,route,a.arm)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        return torch.cat((values,norm.view(1)))
    graph = None
    names = ('loss','forecast','wait_loss','regret','camera_loss','distill','direct',
             'camera_hat','camera_true','witness','late','defer','split','grad_norm')
    begin = len(logs)
    for j in range(begin,a.steps):
        scene = j%3
        choice = np.random.default_rng([a.seed,scene,j//288]).permutation(96)[(j//3)%96]
        item = rows[scene][choice]
        if graph is None:
            buf = clone_input(item)
            if j<begin+3:
                values = step()
            else:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    values = step()
                graph.replay()
        else:
            copy_input(buf,item)
            graph.replay()
        stats = values.tolist()
        if not np.isfinite(stats).all():
            raise FloatingPointError(f'nonfinite update at {j+1}')
        logs.append(dict(step=j+1,scene=TRAIN[scene],sample=int(choice),**dict(zip(names,stats))))
        if (j+1)%96==0 or j+1==a.steps:
            print(a.arm,a.seed,j+1,*[round(v,5) for v in stats[:5]],flush=True)
            atomic(dict(config=config,logs=logs,model=net.state_dict(),
                        optimizer=opt.state_dict()),resume)
    with (folder/'steps.tmp').open('w',newline='') as f:
        writer = csv.DictWriter(f,list(logs[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(logs)
    (folder/'steps.tmp').replace(folder/'steps.csv')
    atomic(dict(**config,model=net.state_dict(),complete=True),model)
    print('complete',sum(p.numel() for p in net.parameters()),torch.cuda.max_memory_allocated(),
          round(perf_counter()-start,3),flush=True)


def preflight(a):
    net,opt,route = initialize(a)
    rows,_ = data(a,route)
    x = rows[0][0]
    loss,_,out = objective(net,x,route,'geo')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    # Check the actual next optimizer step against a saved+restored state.
    a.folder.mkdir(parents=True,exist_ok=True)
    snap = a.folder/'probe.pt'
    atomic(dict(model=net.state_dict(),optimizer=opt.state_dict()),snap)
    def second():
        opt.zero_grad(set_to_none=True)
        objective2,_,_ = objective(net,rows[1][0],route,'geo')
        objective2.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        return objective2.item()
    b = second()
    restored = torch.load(snap,map_location='cpu',weights_only=True)
    net.load_state_dict(restored['model'])
    opt.load_state_dict(restored['optimizer'])
    c = second()
    if abs(b-c)>1.e-5:
        raise ValueError('checkpoint mismatch')
    model = SeedMap(max_additions=3072)
    frames = sensor_stream(a.root,TRAIN[0],a.track_root/f'{TRAIN[0]}_40/track.csv',train=True)
    for _ in range(2):
        _,v = next(frames)
        model.update(v)
    with torch.no_grad():
        out = net(x['x'],1024,route)
        result,_,stats = write(model,x['x'],out,max_splits=16)
    if result.fingerprint==model.fingerprint:
        raise RuntimeError('preflight produced no real edit')
    print('preflight',float(loss.detach()),float(norm),abs(b-c),stats,model.fingerprint,
          result.fingerprint,flush=True)
    snap.unlink()


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('preflight','fit'))
    p.add_argument('--cache',type=Path,default=Path('work/learn/cache'))
    p.add_argument('--pretrained',type=Path,default=Path('../repo/work/learn/mix/fit'))
    p.add_argument('--track-root',type=Path,default=Path('../repo/work/base'))
    p.add_argument('--root',type=Path,default=Path('../data/tum'))
    p.add_argument('--arm',default='geo',choices=('geo','mlp','plain','no_history',
                                                 'wrong_visibility','short'))
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--steps',type=int,default=288)
    p.add_argument('--folder',type=Path,required=True)
    a = p.parse_args()
    setup()
    a.device = 'cuda'
    torch.cuda.set_per_process_memory_fraction(.38)
    with torch.cuda.stream(torch.cuda.Stream()):
        (preflight if a.mode=='preflight' else train)(a)
