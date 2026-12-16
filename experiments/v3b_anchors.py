"""Revisit the exact same online front-end stream with alternative anchor policies."""
import argparse
from pathlib import Path
import json
from time import perf_counter
import numpy as np

from splatgain.v3b_atlas import Atlas, WindowReplay
from experiments.v3_bench import (pairs, poses, read, save, verify_track, role, setup, low,
                                  reference_transform, observation, arrays, Tiled, image_scores, pool)
from experiments.v3_map_projection import bounded_field


def measure(engine, model, view):
    data = arrays(model)
    for mode in ['original','bounded']:
        fields = data if mode=='original' else bounded_field(data,view.K,view.pose,view.size)
        img = engine(fields,view.K,view.pose,view.size)[0]
        yield mode, image_scores(img[...,5],img[...,:3],view)


def record(root, seq, trace, model, folder, tag, device):
    truth = poses(root,[t for t,_,_ in seq])
    origin, T = reference_transform(seq,truth,trace)
    engine = Tiled(device)
    rows, totals = [], []
    for i,(t,_,_) in enumerate(seq):
        if role(i,40)!='query':
            continue
        if t in truth:
            q = observation(root,seq[i],T@truth[t])
            for mode, stats in measure(engine,model,q):
                rows.append(dict(**tag,projection=mode,index=i,points=len(model.counts),status='ok',**stats))
        else:
            for mode in ('original','bounded'):
                rows.append(dict(**tag,projection=mode,index=i,points=len(model.counts),status='missing_reference'))
    for mode in ('original','bounded'):
        totals.append(dict(**tag,projection=mode,origin=origin,integrated=model.frames,
                           **pool([r for r in rows if r['projection']==mode])))
    save(folder/'views.csv',rows)
    save(folder/'summary.csv',totals)
    print(tag,totals[-1]['ok2_pct'],totals[-1]['hit_l1_cm'],flush=True)


def run(a):
    setup()
    root = a.tum/('rgbd_dataset_freiburg'+a.scene)
    folder = a.track/a.scene/'full'
    seq, _ = pairs(root)
    trace = verify_track(seq,read(folder/'track.csv'))
    updates = {}
    if (folder/'revisions.csv').is_file():
        for r in read(folder/'revisions.csv'):
            i, j = int(r['index']), int(r['anchor'])
            if j >= i or j not in trace or i not in trace:
                raise ValueError('noncausal anchor')
            updates.setdefault(i,{})[j] = np.asarray(json.loads(r['after']))
    for policy in a.policies:
        out = a.out/a.scene/policy
        out.mkdir(parents=True,exist_ok=True)
        if (out/'summary.csv').exists():
            continue
        m = Atlas.empty(a.window)
        replay = WindowReplay(m) if policy=='replay' else None
        rows = []
        for i in range(0,len(seq),8):
            entry = dict(scene=a.scene,policy=policy,index=i,integrated=int(i in trace))
            rows.append(entry)
            if i not in trace:
                continue
            f = observation(root,seq[i],trace[i])
            f = low(f,f.pose)
            start = perf_counter()
            u = updates.get(i,{})
            if replay:
                m, stats = replay.push(i,f,u)
            else:
                m, changes = m.revise(u,policy)
                m, stats = m.integrate(i,f)
                stats.update(changes)
            entry.update(ms=1000*(perf_counter()-start),epoch=m.epoch,allocated=m.next_id,
                         **stats)
        audit=m.audit()
        save(out/'writes.csv',rows)
        save(out/'audit.csv',[dict(scene=a.scene, policy=policy, **audit,
                                  epoch=m.epoch, bound=m.horizon, map_sha=m.model.fingerprint)])
        file=out/'final.npz'
        if not file.exists():
            m.model.save(file)
        elif type(m.model).load(file).fingerprint != m.model.fingerprint:
            raise ValueError('resumed map differs')
        record(root,seq,trace,m.model,out,dict(scene=a.scene,policy=policy),a.device)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--track',type=Path,default=Path('work/track'))
    p.add_argument('--tum',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('work/anchors'))
    p.add_argument('--window',type=int,default=16)
    p.add_argument('--policies',nargs='+',choices=['write','rigid','fixed','replay'],
                   default=['write','rigid','fixed','replay'])
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    run(p.parse_args())
