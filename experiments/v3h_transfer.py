"""Exploratory transfer to the full v3g camera stream using real persistent edits.

Use a sparse active subset (depth correspondences and fresh points), never the
full future map. The fixed input trajectory is an offline graph estimate.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from experiments.s7_cross import low
from experiments.v3f_live import Stream, d5, view
from experiments.v3h_rebuild import Frozen, read_poses
from splatgain.v3_learn_data import move, packet, write
from splatgain.v3b_learn import DelayBuffer
from splatgain.v3h_learn import load


def remap(ids,gather,allocated,capacity):
    """Surviving rows retain their UID. Only the second child is a new UID."""
    ids=np.asarray(ids,dtype=np.int64)
    g=np.asarray(gather,dtype=np.int64)
    if len(np.unique(ids))!=len(ids) or (np.diff(ids)<=0).any() or (ids<0).any() or (ids>=allocated).any():
        raise ValueError('invalid permanent IDs')
    if (g<0).any() or (g>=len(ids)).any():
        raise ValueError('missing parent')
    counts=np.bincount(g,minlength=len(ids))
    keep=np.flatnonzero(counts)
    splits=len(g)-len(keep)
    if ((counts>2).any() or not np.array_equal(g[:len(keep)],keep)
            or not np.array_equal(np.sort(g[len(keep):]),np.flatnonzero(counts==2))
            or allocated+splits>capacity):
        raise ValueError('noncanonical topology edit')
    return np.r_[ids[keep],np.arange(allocated,allocated+splits,dtype=np.int64)],ids[counts==0],splits


class LearnedMap(Stream):
    def __init__(self,lib):
        super().__init__(19200+3827*3072+1276*32,lib)
        self.alive=np.zeros(len(self.counts),bool)
        self.review=DelayBuffer(max_splits=16)
        self.selected=None
        self.old=None

    def pick(self,T,K,depth=None):
        selected=super().pick(T,K,depth)
        if self.n and not len(selected):
            selected=np.array([self.alive[:self.n].argmax()],dtype=np.int64)
        if not self.alive[selected].all():
            raise ValueError('retired point reused')
        self.selected=selected,self.counts[selected].copy()
        return selected

    def commit(self,ids,model,gather):
        updated,retired,added=remap(ids,gather,self.n,len(self.counts))
        if (len(updated)!=len(model.counts) or not self.alive[ids].all()
                or not np.isfinite(model.field.center.numpy()).all()):
            raise ValueError('stale commit')
        for name,tensor in self.store.items():
            tensor[updated]=torch.from_numpy(updated) if name=='ids' else getattr(model.field,name)
        self.counts[updated]=model.counts
        self.alive[updated]=True
        self.alive[retired]=False
        # v3f_accum rejects nonfinite projected depth. Final arrays are compacted.
        self.gpu[retired]=float('nan')
        self.hits[retired]=0
        self.refresh(updated)
        self.n+=added
        return updated

    @torch.no_grad()
    def advance(self,k,f,net,route,tokens):
        log=dict(index=k,sites=0,edited=0,drop=0,split=0,deferred=0,accepted=0,
                 withdrawn=0,accepted_splits=0,stale=0,skipped=0)
        if self.review.items is not None:
            r=self.review.items
            ids=np.unique(np.r_[self.pick(f.pose,f.K,f.depth),r['uid'],r['child'][r['child']>=0]])
            ids=ids[self.alive[ids]]
            m,g,stats=self.review.review(self.model(ids),ids,f,0)
            for name in ('accepted','withdrawn','accepted_splits','stale'):
                log[name]=stats[name]
            if stats['accepted']+stats['withdrawn']:
                self.commit(ids,m,g)
        start=self.n
        self.integrate(k,f)
        self.alive[start:self.n]=True
        self.history.clear()  # all camera versions are fixed during this replay
        selected,prior=self.selected
        if self.old is not None and k%8==0:
            ids=np.r_[selected,np.arange(start,self.n,dtype=np.int64)]
            trial=self.model(ids)
            try:
                x=packet(SimpleNamespace(counts=prior),trial,f,self.old,sites=204)
            except ValueError as err:
                if str(err)!='too few projected active sites':
                    raise
                log['skipped']=1
            else:
                x=move(x,'cuda')
                pred=net(x,tokens,route)
                trial,g,stats=write(trial,x,pred,max_splits=16-log['accepted_splits'])
                fresh=self.commit(ids,trial,g)
                self.review.record(ids,fresh,x,pred,g,0)
                log.update(sites=len(x['p']),deferred=int(pred.defer.sum()))
                for name in ('edited','drop','split'):
                    log[name]=stats[name]
        self.old=f
        log.update(allocated=self.n,active=int(self.alive[:self.n].sum()) if k%128==0 else '')
        return log


def run(weights,manifest,sensors,cache,lib,trajectory,source,out):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with manifest.open() as f:
        row,=[r for r in csv.DictReader(f) if f"{r['arm']}_{r['seed']}"==weights.stem]
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=row['model_sha256']:
        raise ValueError('wrong checkpoint')
    net,route,tokens=load(weights)
    if (net.seed not in (11,29,47) or net.label not in ('joint','diag')
            or (net.label,str(net.seed))!=(row['arm'],row['seed'])):
        raise ValueError('wrong transfer arm')
    clip=Frozen(sensors,cache)
    with (source/'issued.csv').open() as f:
        prior=list(csv.DictReader(f))
    if [(int(r['id']),int(r['ns'])) for r in prior]!=list(clip.times.items()):
        raise ValueError('wrong clocks')
    trace=read_poses(trajectory,[int(r['id']) for r in prior if r['T_wc']])
    poses={k:trace[k] for k in clip.order}
    steps=np.load(source/'D5.npz')['steps']
    state=LearnedMap(lib)
    out.mkdir(parents=True,exist_ok=False)
    counts={}
    logs=[]
    with (out/'events.csv').open('x') as f:
        for j,(k,T) in enumerate(poses.items()):
            frame=clip.sensor(k)
            counts[k]=int(np.count_nonzero(frame.depth))
            event=state.advance(k,low(view(frame,T),T),net,route,tokens)
            if not j:
                w=csv.DictWriter(f,fieldnames=list(event),lineterminator='\n')
                w.writeheader()
            w.writerow(event)
            logs.append(event)
            if not j%100:
                f.flush()
                print(net.label,'write',j,k,state.n,flush=True)
    trailing=state.review.expire()
    model=state.model(np.flatnonzero(state.alive))
    model.field.ids.copy_(torch.arange(len(model.counts)))
    info=dict(arm=net.label,seed=net.seed,writes=model.frames,points=len(model.counts),
              calls=sum(v['sites']>0 for v in logs),trailing=trailing,
              **{name:sum(v[name] for v in logs) for name in
                ('edited','drop','split','deferred','accepted','withdrawn','accepted_splits','stale','skipped')})
    if (info['writes']!=3827 or info['calls']+info['skipped']!=1275 or not info['edited']):
        raise ValueError(info)
    del net,state
    torch.cuda.empty_cache()
    print(info,flush=True)
    d5(clip,poses,counts,model,out,fixed_steps=steps)
    (out/'done.json').write_text(json.dumps(info,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','manifest','sensors','cache','lib','trajectory','source','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
