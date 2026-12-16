"""Offline exact sparse journal replay and both projections at immutable snapshots."""
from argparse import ArgumentParser
from dataclasses import fields
from pathlib import Path
from collections import defaultdict
import json

import numpy as np

from experiments.v3_bench import (read,save,setup,low,pairs,poses,role,verify_track,observation,
                                  reference_transform,Tiled,pool,motion_scores)
from experiments.v3b_anchors import measure
from experiments.v3b_stream import tick
from splatgain.v3b_atlas import Atlas
from splatgain.v3b_patch import Patch
from splatgain.v3b_publish import last_ready


def selected(seq, folder, paced, events, writes):
    epochs = json.loads((folder/'epochs.json').read_text())
    out = {}
    accepted = {int(e['index']): e for e in events if e['kind']=='edit' and e['status']=='accepted'}
    times = []
    for e in events:
        if e['kind']=='render' and e['status']=='ready':
            r = dict(e)
            for k in ('index','edit','epoch'):
                r[k]=int(e[k])
            for k in ('end','due'):
                r[k]=float(e[k])
            if r['edit'] and r['index'] not in accepted:
                raise ValueError('stale refined publication')
            times.append(r)
    good = [int(r['index']) for r in writes if int(r['integrated'])]
    for i in range(39,len(seq),40):
        if paced:
            due=tick(seq,i)
            r=last_ready(times,epochs,due)
            if r:
                out[i]=dict(key=r['index'],edit=r['edit'],age_ms=due-r['due'],
                            delivered_ms=r['end']-r['due'],epoch=r['epoch'])
            else:
                out[i]=dict(key=-1,edit=0)
        else:
            key=max((k for k in good if k<i), default=-1)
            out[i]=dict(key=key,edit=int(key in accepted))
    return out


def replay(a, scene, name):
    folder=a.source/scene/name
    cfg,=read(folder/'done.csv')
    out=folder/'eval'
    if (out/'quality.csv').exists():
        return
    out.mkdir(exist_ok=True)
    root=a.tum/('rgbd_dataset_freiburg'+scene)
    seq,_=pairs(root)
    trace=read(folder/'track.csv')
    poses_online=verify_track(seq,trace)
    truth=poses(root,[t for t,_,_ in seq])
    origin,T=reference_transform(seq,truth,poses_online)
    engine=Tiled(a.device)
    rows=read(folder/'writes.csv')
    if [int(r['index']) for r in rows]!=list(range(0,len(seq),8)):
        raise ValueError('missing scheduled slot')
    events=read(folder/'events.csv') if (folder/'events.csv').exists() else []
    paced=int(cfg['paced'])
    selected_views=selected(seq,folder,paced,events,rows)
    needed=defaultdict(list)
    for i,r in selected_views.items():
        if r['key']>=i:
            raise ValueError('noncausal read')
        needed[r['key'],r['edit']].append(i)
    m=Atlas.empty(a.window)
    scores=[]
    tag=dict(scene=scene,arm=name)
    prefix='available' if paced else 'prefix'
    def score(i,model,clock):
        t=seq[i][0]
        meta=dict(**tag,index=i,clock=clock,points=len(model.counts) if model else 0)
        if clock!= 'final':
            meta.update(selected_views[i])
        if t not in truth or model is None:
            count=0
            if t in truth:
                q=observation(root,seq[i],T@truth[t])
                count=int((q.depth>0).sum())
            for proj in ['original','bounded']:
                scores.append(dict(**meta,projection=proj,status='no_image' if t in truth else 'no_reference',valid=count))
            return
        q=observation(root,seq[i],T@truth[t])
        for proj, result in measure(engine,model,q):
            scores.append(dict(**meta,projection=proj,status='ok',**result))
    for i in needed[-1,0]:
        score(i,None,prefix)
    with np.load(folder/'patches.npz',allow_pickle=False) as data:
        def apply(state,i,when):
            key=f'{i}_{when}_'
            if key+'attr' not in data:
                return state
            return Patch(**{k.name:data[key+k.name] for k in fields(Patch)}).apply(state)
        for r in rows:
            k=int(r['index'])
            if not int(r['integrated']):
                if k in poses_online:
                    raise ValueError('ignored valid camera')
                continue
            revisions={int(i):np.array(t) for i,t in json.loads(r['revisions']).items()}
            if any(i>=k for i in revisions):
                raise ValueError('future revision')
            m,_=m.revise(revisions,cfg['anchors'])
            m=apply(m,k,'pre')
            f=observation(root,seq[k],poses_online[k])
            m,_=m.integrate(k,low(f,f.pose))
            if len(m.uid)!=int(r['points']) or m.epoch!=int(r['epoch']):
                raise ValueError(f'diverged at {k}')
            for i in needed[k,0]:
                score(i,m.model,prefix)
            m=apply(m,k,'post')
            for i in needed[k,1]:
                score(i,m.model,prefix)
    if m.model.fingerprint!=cfg['sha']:
        raise ValueError('final digest')
    with np.load(folder/'ids.npz',allow_pickle=False) as ids:
        for key in ('uid','seen','owner','parent'):
            np.testing.assert_array_equal(ids[key],getattr(m,key))
    for i in selected_views:
        score(i,m.model,'final')
    save(out/'queries.csv',scores)
    estimates=motion_scores(trace,poses(root,[float(r['rgb_time']) for r in trace]))
    save(out/'motion.csv',[dict(**tag,origin=origin,**estimates)])
    total=[]
    for clock in [prefix,'final']:
        for proj in ['original','bounded']:
            part=[r for r in scores if r['clock']==clock and r['projection']==proj]
            if sorted(r['index'] for r in part)!=sorted(selected_views):
                raise ValueError('query ledger incomplete')
            supported=[r for r in part if r['status']!='no_reference']
            n=sum(r['valid'] for r in supported)
            available=[r for r in supported if r['status']=='ok']
            fresh=[r for r in available if r.get('age_ms',0)<=float(cfg['budget'])]
            stats=pool(part)
            for key,group in [('available',available),('fresh',fresh)]:
                if key=='fresh' and (not paced or clock=='final'):
                    continue
                stats[key+'_views']=len(group)
                stats[key+'_ok2']=100*sum(r['ok2'] for r in group)/n if n else ''
                stats[key+'_miss']=100*(1-sum(r['hit'] for r in group)/n) if n else ''
                loss=sum(r['l1_sum_m']-r['hit'] for r in group)+n
                stats[key+'_penalty_cm']=100*loss/n if n else ''
            total.append(dict(**tag,clock=clock,projection=proj,possible=n,**stats))
    save(out/'quality.csv',total)
    print(scene,name,'verified',m.edits,total[-1].get('ok2_pct'),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('work/system'))
    p.add_argument('--tum',type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--window',type=int,default=16)
    p.add_argument('runs',nargs='+')
    a=p.parse_args()
    setup()
    for pair in a.runs:
        replay(a,*pair.split('/'))
