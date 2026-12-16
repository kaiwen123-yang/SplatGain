"""Closed-loop SeedMap edits on autonomous development tracks. No reference until seal."""
import argparse
from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import math

import numpy as np
import torch

from experiments.s7_views import measures
from experiments.s8_joint import setup
from experiments.s9_report import save
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.tiled import Tiled
from splatgain.v3.tum import pairs, poses, role
from splatgain.v3_learn import Operator, rot
from splatgain.v3_learn_data import DEV, guard, move, packet, sensor_stream, write
from splatgain.v3_learn_fit import solve, verify_action


def load(path,device):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    if checkpoint.get('complete') is not True:
        raise ValueError('incomplete model')
    for s in checkpoint['scenes']:
        guard(s,True)
    net = Operator(**checkpoint['network'])
    net.load_state_dict(checkpoint['model'])
    # No second forward means the recurrent projection never received a
    # gradient. Preserve legacy behavior only under an explicit replay flag.
    net.trained_recurrence = checkpoint['unroll']>1 and checkpoint['route']!='no_history'
    return net.to(device).eval(),checkpoint['route'],checkpoint['tokens']


def run(args):
    scene = args.scene
    guard(scene,False)
    if args.checkpoint:
        model,route,tokens = load(args.checkpoint,args.device)
        if args.arm != model.kind:
            raise ValueError('wrong model for this arm')
    else:
        model,route,tokens = None,'full',args.tokens
        if args.arm not in ('seed','analytic','adam','lm'):
            raise ValueError('trained arms require a checkpoint')
    carry = model is not None and (args.memory=='legacy' or
                                   (args.memory=='auto' and model.trained_recurrence))
    if args.override:
        route = args.override
    if args.eval_tokens:
        tokens = args.eval_tokens
    sites = (tokens-1)//5
    limit = 256 if args.max_splits is None else args.max_splits
    if limit < 0:
        raise ValueError('negative split budget')
    memory,history,state,prior = None,None,SeedMap(max_additions=3072),np.eye(4)
    events,sealed = [],{}
    older = None
    packets,_ = pairs(args.root/('rgbd_dataset_freiburg'+scene))
    queries = [i for i in range(len(packets)) if role(i,40)=='query']
    waiting = iter(queries)
    nxt = next(waiting,None)
    for i,view in sensor_stream(args.root,scene,args.track,train=False):
        while nxt is not None and nxt<i:
            sealed[nxt] = copy(state)
            nxt = next(waiting,None)
        row = dict(scene=scene,arm=args.arm,route=route,tokens=tokens,index=i,
                   integrated=int(view is not None),added=0,points=len(state.counts),
                   keep=0,edited=0,drop=0,split=0,rejected_birth=0,pose_mm=0.,pose_deg=0.,
                   propagated=0,request=0,mapping_ms=0.)
        if args.memory!='auto':
            row.update(memory_policy=args.memory,carried=int(carry))
        if args.max_splits is not None:
            row.update(split_cap=limit,raw_split=0,raw_edit=0,raw_drop=0,raw_keep=0)
        if args.verify:
            row.update(requested=0,local_reject=0,third_reject=0,unknown=0)
        if view is not None:
            t = perf_counter()
            base = view.pose
            view = replace(view,pose=prior@base)
            trial = copy(state)
            row['added'] = trial.update(view)['added']
            if history is not None and args.arm!='seed':
                x = move(packet(state,trial,view,history,sites=sites),args.device)
                with torch.no_grad():
                    if model is None:
                        out = solve(x,args.arm,args.adam_steps)
                    else:
                        out = model(x,tokens,route,state=memory)
                        memory = out.memory if carry else None
                    if args.verify:
                        from splatgain.v3_learn_data import visibility, packed
                        v = None
                        if older is not None:
                            ids = x['ids'].cpu().numpy()
                            v = move(visibility(packed(trial.field),ids,older),args.device)
                        out,veto = verify_action(x,out,v)
                        row.update(veto)
                    if args.max_splits is not None:
                        counts = torch.bincount(out.logits.argmax(1),minlength=4).cpu().tolist()
                        row.update(raw_keep=counts[0],raw_edit=counts[1],
                                   raw_drop=counts[2],raw_split=counts[3])
                    trial,_,stats = write(trial,x,out,max_splits=limit)
                    row.update(stats)
                    row['pose_mm'] = 1000*float(out.pose[:3].norm())
                    row['pose_deg'] = math.degrees(float(out.pose[3:].norm()))
                    row['request'] = int(out.propagation>0)
                    # Never propagate silently. This arm is registered separately.
                    if args.propagate and row['request']:
                        inc = np.eye(4)
                        inc[:3,:3] = rot(out.pose[3:].double()).cpu().numpy()
                        inc[:3,3] = out.pose[:3].cpu().numpy()
                        prior = view.pose @ np.linalg.inv(inc) @ np.linalg.inv(base)
                        row['propagated'] = 1
            older,history,state = history,view,trial
            row.update(points=len(state.counts),mapping_ms=(perf_counter()-t)*1000)
        if i%160==0:
            print(scene,args.arm,i,row['points'],flush=True)
        events.append(row)
    while nxt is not None:
        sealed[nxt] = copy(state)
        nxt = next(waiting,None)
    save(args.folder/'events.csv',events)
    if args.final_refit:
        if args.propagate:
            raise ValueError('refit requires the unmodified track')
        from experiments import v3_map_fit as D
        from experiments.v3_map_seed import inputs
        root = args.root/('rgbd_dataset_freiburg'+scene)
        frames = [v for _,v in inputs(root,packets,args.track) if v is not None]
        state.save(args.folder/'before_refit.npz')
        views = D.Keyframes.from_frames(frames)
        D.refit(state,views,D.schedule(frames,args.final_refit),5,
                [args.final_refit],args.folder,'D5')
        state = SeedMap.load(args.folder/f'D5_k{args.final_refit}.npz')
    state.save(args.folder/'map.npz')
    print('sealed',state.fingerprint,flush=True)
    # Only after all state changes have been persisted may reference scoring begin.
    root = args.root/('rgbd_dataset_freiburg'+scene)
    refs = poses(root,[t for t,_,_ in packets])
    scorer = Tiled(args.device,build_dir=args.build)
    scores = []
    for i in queries:
        t,_,entry = packets[i]
        if t not in refs:
            print('reference unavailable',i,flush=True)
            scores.append(dict(scene=scene,arm=args.arm,route=route,tokens=tokens,
                               index=i,clock='both',success=0))
            continue
        q = next(read_frames([entry],root))
        pose = np.linalg.solve(refs[packets[0][0]],refs[t])
        view = Frame(q.uid,t,q.K,pose,q.rgb,q.depth)
        for clock,m in (('arrival',sealed.pop(i)),('final',state)):
            field = {k:v.numpy() for k,v in vars(m.field).items()}
            img = scorer(field,view.K,pose,view.size)[0]
            z = np.where(img[...,5]>0,img[...,5],np.inf)
            stats,_ = measures(z,img[...,:3],view)
            hit = np.isfinite(z)&(view.depth>0)
            scores.append(dict(scene=scene,arm=args.arm,route=route,tokens=tokens,
                               index=i,clock=clock,success=1,rgb_time=t,last_map_time=m.last_time,
                               points=len(m.counts),hit=int(hit.sum()),
                               abs_depth_m=float(np.abs(z[hit]-view.depth[hit]).astype(float).sum()),
                               **{k:v for k,v in stats.items() if not k.startswith('obj_')}))
    cols = {k:'' for row in scores for k in row}
    save(args.folder/'scores.csv',[{**cols,**r} for r in scores])
    print('scored',len(scores),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scene',choices=DEV,required=True)
    p.add_argument('--arm',required=True)
    p.add_argument('--tokens',type=int,default=1024)
    p.add_argument('--eval-tokens',type=int)
    p.add_argument('--max-splits',type=int)
    p.add_argument('--adam-steps',type=int,default=8)
    p.add_argument('--override',choices=('wrong_visibility','no_history','no_camera',
                                         'no_competition','no_solve','full'))
    p.add_argument('--memory',choices=('auto','off','legacy'),default='auto')
    p.add_argument('--propagate',action='store_true')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--final-refit',type=int,default=0)
    p.add_argument('--track',type=Path,required=True)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--build',default='work/learn/build')
    args = p.parse_args()
    args.folder.mkdir(exist_ok=False,parents=True)
    setup()
    run(args)
