"""Paired prefix policy intervention evaluated up to 16 later sensor writes, no query inputs."""
from copy import copy
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from experiments.v3k_forks import panel,intervene,rollout
from experiments.v3i_learn_stream import Ledger
from experiments.v3l_stream import inference,policy,SEEDS,SCENES
from experiments.v3h_stream_report import publish
from splatgain.v3_learn_data import packet,TRAIN,sensor_stream
from splatgain.v3l_learn import packet as observed
from splatgain.seedmap import SeedMap


@torch.no_grad()
def evaluate(scene):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if scene not in SCENES:raise ValueError('unknown stream')
    data=sensor_stream(Path('data'),scene,Path('tracks')/(scene+'.csv'),train=scene in TRAIN)
    samples=[(i,f) for i,f in data if f is not None]
    # The common prefix uses ordinary updates exclusively. The edited branches
    # see exactly the same subsequent valid sensor frames and no more edits.
    windows=np.linspace(1,len(samples)-17,num=12,dtype=int)
    if len(set(windows))!=12:raise ValueError('too few valid frames')
    models=[(a,k,inference(a,k,'cuda')[0]) for k in SEEDS for a in ('trace','pool','split')]
    models.insert(0,('direct',0,None))
    state=SeedMap(max_additions=3072)
    ledger=Ledger()
    stats=[]
    for pos,(i,f) in enumerate(samples):
        before=copy(state)
        state.update(f)
        ids=np.arange(len(state.counts))
        hit=np.flatnonzero(state.counts[:len(before.counts)]!=before.counts)
        ledger.record(before,state,hit,ids,len(ids))
        if pos not in windows:continue
        x=packet(before,state,f,samples[pos-1][1],sites=204)
        rev=ledger.revisions(state,ids,x)
        feat,props=observed(x,rev)
        prior=ledger.store[x['ids'],:6]
        # Lock all actions before constructing the future stencil panel.
        acts=[policy(a,net,feat,props)['act']-1 for a,_,net in models]
        future=[frame for _,frame in samples[pos+1:pos+17]]
        views=panel(state,x,future,(1,2,4,8,16))
        if len(future)!=16:raise ValueError('short exposure')
        for (arm,seed,_),act in zip(models,acts,strict=True):
            branch=intervene(state,x,props,act,prior)
            costs,_,detail=rollout(branch,views,future,x['ids'].numpy())
            for cost,(h,pixels,hit,z,good,rgb) in zip(costs,detail,strict=True):
                stats.append(dict(scene=scene,arm=arm,seed=seed,window=int(np.searchsorted(windows,pos)),h=h,
                        elapsed=samples[pos+h][0]-i,edits=int((act>=0).sum()),pixels=pixels,hit=hit,
                        ok10=good,abs_m=z,rgb_sse=rgb,stencil_cost=float(cost.double().sum())))
        print(scene,pos,len(stats),flush=True)
    if len(stats)!=600 or any(x['edits']!=64 for x in stats):raise ValueError('incomplete replay')
    publish(Path('output'),'horizon_'+scene,stats)


if __name__=='__main__':evaluate(sys.argv[1])
