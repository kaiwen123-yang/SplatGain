"""Alternate eager and captured inference on identical causal sensor packets."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

import torch
import numpy as np

from experiments.v3_bench import read,save,setup,low,pairs,verify_track,observation
from splatgain.v3b_atlas import Atlas
from splatgain.v3b_graph import Captured
from splatgain.v3b_learn import load
from splatgain.v3_learn_data import packet,move,write


@torch.no_grad()
def check(a):
    setup()
    root=a.tum/('rgbd_dataset_freiburg'+a.scene)
    seq,_=pairs(root)
    path=a.source/a.scene/a.control
    info,=read(path/'done.csv')
    if info['model']!='seed':
        raise ValueError('only unedited controls')
    cameras=verify_track(seq,read(path/'track.csv'))
    model,route,tokens=load(a.model)
    graph=Captured(model,route,tokens)
    atlas=Atlas.empty(int(info['window']))
    results=[]
    for row in read(path/'writes.csv'):
        i=int(row['index'])
        if row['integrated']=='0':
            continue
        changes={int(k):np.array(v) for k,v in json.loads(row['revisions']).items()}
        if any(k>=i for k in changes):
            raise ValueError('noncausal revision')
        prior,_=atlas.revise(changes,info['anchors'])
        f=observation(root,seq[i],cameras[i])
        frame=low(f,f.pose)
        atlas,_=prior.integrate(i,frame)
        if not prior.history:
            continue
        t=perf_counter()
        x=move(packet(prior.model,atlas.model,frame,prior.history[-1].frame,sites=(tokens-1)//5),'cuda')
        torch.cuda.synchronize()
        result=dict(scene=a.scene,index=i,points=len(atlas.uid),packet_ms=(perf_counter()-t)*1000)
        decisions={}
        arms=[('eager',model),('graph',graph)]
        for name,net in (arms[::-1] if len(results)%2 else arms):
            t=perf_counter()
            decisions[name]=net(x,tokens,route)
            torch.cuda.synchronize()
            result[name+'_ms']=(perf_counter()-t)*1000
        errors=[]
        for k,u in vars(decisions['eager']).items():
            v=getattr(decisions['graph'],k)
            if u is None:
                assert v is None
            elif u.is_floating_point():
                errors.append((u-v).abs().max().item())
                torch.testing.assert_close(u,v)
            elif not torch.equal(u,v):
                raise ValueError('changed '+k)
        maps=[]
        for name in ['eager','graph']:
            t=perf_counter()
            direct=a.compact and name=='graph'
            new,g,stats=write(atlas.model,x,decisions[name],max_splits=16,compact=direct)
            middle=perf_counter()
            out=atlas.apply(new,g,compact=direct)
            end=perf_counter()
            result[name+'_write_ms']=(middle-t)*1000
            result[name+'_lineage_ms']=(end-middle)*1000
            maps.append((out.model.fingerprint,out))
        for left,right in zip(maps[0][1].history,maps[1][1].history,strict=True):
            np.testing.assert_array_equal(left.uid,right.uid)
            np.testing.assert_array_equal(left.pixels,right.pixels)
        result.update(error=max(errors),equal=int(maps[0][0]==maps[1][0] and
                      np.array_equal(maps[0][1].uid,maps[1][1].uid)),compact=int(a.compact),**stats)
        if not result['equal']:
            raise ValueError('map changed')
        results.append(result)
    if atlas.model.fingerprint!=info['sha']:
        raise ValueError('baseline changed')
    save(a.out,results)
    print(len(results),max(r['error'] for r in results))
    for key in results[0]:
        if key.endswith('_ms'):
            print(key,np.percentile([r[key] for r in results],[10,50,90]))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--tum',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('work/system'))
    p.add_argument('--control',default='pipe_seed')
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--compact',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    check(p.parse_args())
