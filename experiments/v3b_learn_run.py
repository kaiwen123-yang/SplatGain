"""Causal delayed edits with persistent IDs and off-line dual terminal readout."""
from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
import json

import numpy as np
import torch

from experiments.s8_joint import setup
from experiments.s9_report import read,save
from experiments.v3_map_projection import bounded_field
from experiments.v3_map_seed import arrays, checkpoint, queries
from experiments.s7_views import measures
from splatgain.seedmap import SeedMap
from splatgain.tiled import Tiled
from splatgain.v3.tum import pairs
from splatgain.v3_learn_data import DEV, move, packet, sensor_stream, write
from splatgain.v3_learn_fit import solve
from splatgain.v3b_learn import DelayBuffer,load


def lineage(ids, gather, next_id):
    """The primary occurrence keeps its UID. Only children allocate new IDs."""
    index = np.asarray(gather)
    if (index<0).any() or (index>=len(ids)).any():
        raise ValueError('stale row set')
    count = np.bincount(index,minlength=len(ids))
    survivors = np.flatnonzero(count)
    if not np.array_equal(index[:len(survivors)],survivors) or np.any(count>2):
        raise ValueError('unordered or duplicate primary child')
    new = len(index)-len(survivors)
    return np.r_[ids[survivors],np.arange(next_id,next_id+new,dtype=np.int64)],next_id+new


def decide(x,solver,kind,policy):
    if solver is None:
        b = solve(x,kind,8)
        action = b.logits.argmax(1)
        return SimpleNamespace(**vars(b),defer=torch.zeros_like(action,dtype=torch.bool),
                               pending=action,regret=torch.ones_like(action,dtype=x['p'].dtype),
                               camera_gain=x['p'].new_zeros(()))
    net,route,tokens = solver
    override = 'full' if policy in ('no_undo','no_review') else policy
    return net(x,tokens,route,policy=override)


def run(args,output,*,loader=load):
    model = SeedMap(max_additions=3072)
    ids = np.array([],dtype=np.int64)
    next_id = 0
    buffer = DelayBuffer(max_splits=args.budget,undo=args.policy!='no_undo')
    solver = loader(args.model,args.device) if args.model else None
    if solver is not None and (solver[0].label!=args.arm or solver[0].seed!=args.seed):
        raise ValueError('wrong model or random seed')
    old,events = None,[]
    stream = sensor_stream(args.root,args.scene,args.track,train=False)
    start = perf_counter_ns()
    for i,v in stream:
        event = dict(index=i,integrated=int(v is not None),points=len(ids),added=0,matched=0,
                     sites=0,keep=0,edited=0,drop=0,split=0,rejected_birth=0,
                     asked_split=0,requested_wait=0,pending=0,checked=0,unseen=0,stale=0,
                     accepted=0,withdrawn=0,undone_splits=0,accepted_splits=0,
                     accepted_drops=0,over_budget=0,camera_gain='',pose_mm='',pose_deg='',
                     review_ms=0.,predict_ms=0.,write_ms=0.,total_ms=0.)
        begin = perf_counter_ns()
        if v is not None:
            if buffer.items is not None:
                model,idx,stats = buffer.review(model,ids,v,0)
                ids,next_id = lineage(ids,idx,next_id)
                event.update(stats)
                event['review_ms'] = (perf_counter_ns()-begin)/1.e6
            trial = copy(model)
            result = trial.update(v)
            event.update(added=result['added'],matched=result['matched'])
            ids = np.r_[ids,np.arange(next_id,next_id+result['added'],dtype=np.int64)]
            next_id += result['added']
            if old is not None and args.arm!='seed':
                tick = perf_counter_ns()
                x = move(packet(model,trial,v,old,sites=204),args.device)
                with torch.no_grad():
                    out = decide(x,solver,args.arm,args.policy)
                    action = out.logits.argmax(1)
                    event.update(sites=len(action),asked_split=int((action==3).sum()),
                                 requested_wait=int(out.defer.sum()),camera_gain=float(out.camera_gain),
                                 pose_mm=float(1000*out.pose[:3].norm()),
                                 pose_deg=float(torch.rad2deg(out.pose[3:].norm())))
                    event['predict_ms'] = (perf_counter_ns()-tick)/1.e6
                    tick = perf_counter_ns()
                    remaining = args.budget-event['accepted_splits']
                    trial,gather,edit_stats = write(trial,x,out,max_splits=remaining)
                    event.update(edit_stats)
                    fresh,next_id = lineage(ids,gather,next_id)
                    if args.policy!='no_review':
                        buffer.record(ids,fresh,x,out,gather,0)
                    ids = fresh
                    event['write_ms'] = (perf_counter_ns()-tick)/1.e6
            model,old = trial,v
            event['points'] = len(model.counts)
            if (len(ids)!=len(model.counts) or np.any(np.diff(ids)<=0)
                    or event['split']+event['accepted_splits']>args.budget):
                raise RuntimeError('invalid map update')
        event['total_ms'] = (perf_counter_ns()-begin)/1.e6
        events.append(event)
        if i%240==0:
            print(args.scene,args.arm,args.policy,i,len(ids),flush=True)
    checkpoint(output/'map.npz',model)
    np.save(output/'uid.npy',ids)
    save(output/'events.csv',events)
    summary = dict(scene=args.scene,arm=args.arm,policy=args.policy,seed=args.seed,
                   budget=args.budget,track_sha=sha256(args.track.read_bytes()).hexdigest(),
                   output_sha=model.fingerprint,ids_sha=sha256(ids.tobytes()).hexdigest(),
                   writes=model.frames,planned=len(events),points=len(ids),allocated_ids=next_id,
                   pending_tail=buffer.expire(),wall_ms=(perf_counter_ns()-start)/1.e6)
    save(output/'sealed.csv',[summary])
    print('sealed',summary,flush=True)
    return model


def readout(engine,model,q,bounded):
    fields = arrays(model)
    if bounded:
        fields = bounded_field(fields,q.K,q.pose,q.size)
    raw = engine(fields,q.K,q.pose,q.size)[0]
    z = np.where(raw[...,5]>0,raw[...,5],np.inf)
    good = q.depth>0
    hit = good & np.isfinite(z)
    stats,_ = measures(z,raw[...,:3],q)
    return dict(**{k:v for k,v in stats.items() if not k.startswith('obj_')},
                hit=int(hit.sum()),abs_m=float(np.abs(z[hit]-q.depth[hit]).sum()),
                far=int((hit & (z>q.depth+.1)).sum())),z


def compare_reference(stats,z,reference,q):
    common = np.isfinite(z)&np.isfinite(reference)&(q.depth>0)
    stats.update(common=int(common.sum()),common_abs_m=float(np.abs(z[common]-q.depth[common]).sum()),
                 ref_common_abs_m=float(np.abs(reference[common]-q.depth[common]).sum()),
                 repairs2=int(((np.abs(z-q.depth)<=.02)&(np.abs(reference-q.depth)>.02)&(q.depth>0)).sum()),
                 harms2=int(((np.abs(z-q.depth)>.02)&(np.abs(reference-q.depth)<=.02)&(q.depth>0)).sum()))
    return stats


def score(a,model):
    # No reference images or poses were opened during run().
    root = a.root/('rgbd_dataset_freiburg'+a.scene)
    engine = Tiled(a.device,build_dir='work/learn/render')
    ref = a.reference
    if a.arm!='seed':
        baseline = read(ref/'sealed.csv')[0]
        if (baseline['scene']!=a.scene or baseline['arm']!='seed'
                or baseline['track_sha']!=sha256(a.track.read_bytes()).hexdigest()):
            raise ValueError('reference and proposal tracks do not match')
    results = []
    for i,q in queries(root,pairs(root)[0]):
        for mode in ('raw','bounded'):
            stats = dict(index=i,readout=mode,scored=int(q.pose is not None))
            if q.pose is not None:
                metrics,z = readout(engine,model,q,mode=='bounded')
                if a.arm=='seed':
                    np.save(a.folder/f'{mode}_{i}.npy',z)
                    base = z
                else:
                    base = np.load(ref/f'{mode}_{i}.npy',allow_pickle=False)
                stats.update(compare_reference(metrics,z,base,q))
            results.append(stats)
    cols = {k:'' for r in results for k in r}
    save(a.folder/'scores.csv',[{**cols,**s} for s in results])
    print('done',len(results),flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('../data/tum'))
    p.add_argument('--track',type=Path,required=True)
    p.add_argument('--scene',choices=DEV,required=True)
    p.add_argument('--arm',required=True)
    p.add_argument('--policy',default='full')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--model',type=Path)
    p.add_argument('--budget',type=int,default=16)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--reference',type=Path)
    p.add_argument('--folder',type=Path,required=True)
    a = p.parse_args()
    if a.arm!='seed' and a.reference is None:
        p.error('supply a matching reference for post-seal evaluation')
    if a.budget<0:
        p.error('negative split quota')
    setup()
    a.folder.mkdir(parents=True,exist_ok=False)
    score(a,run(a,a.folder))
