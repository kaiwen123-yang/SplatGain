"""Measure gained and damaged pixels on exactly the same held references, not only a net mean."""
import os,sys,time
from pathlib import Path
import cv2
import torch
import numpy as np
from experiments.v3l_score import field,query_list,render
from experiments.v3h_stream_report import read,publish
from experiments.v3o_stream import SEEDS,SCENES


@torch.inference_mode()
def run(s):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    prev=Path(os.environ['PREV'])/'run'
    prior=Path(os.environ['PRIOR'])/'run'
    tasks=[('plain',0),('direct',0),('directtrust',0),('directsync',0),('directwait',0),('go',0)]
    tasks+=[(a,k) for k in SEEDS for a in ('dual','joint','surface','mlp','passive','early','blind','pair',
                                       'wait','mlpwait','trust','mlptrust','synchronized','mlpsync','dense','densemlp')]
    tasks+=[(a,11) for a in ('cap20','cap5','cap1')]
    references=[(i,q) for i,q in query_list(s) if q.pose is not None]
    details=[]
    checks={}
    def render_one(arm,k):
        key=f'{arm}_{k}'
        folder=prev/'external'/s if arm=='go' else (prev if arm in ('plain','dual') else prior if arm=='joint' else Path('.'))/'maps'/s/key
        net,sha,track,count=field(folder,arm=='go')
        p=(prev if arm=='plain' else Path('.'))/'scores'/s/key
        rec,=read(p/'summary.csv')
        if rec['map_sha']!=sha or rec['track']!=track or int(rec['writes'])!=count:raise ValueError('changed map')
        expected=read(p/'per_view.csv')
        data=[]
        for (i,q),v in zip(references,expected,strict=True):
            _,z=render(net,q)
            gt=q.depth.astype('d')
            valid=(gt>=.3)&(gt<=8.)
            ok=((z>0)&(np.abs(z-gt)<=.1))[valid]
            if i!=int(v['index']) or int(ok.sum())!=int(v['ok10']):raise ValueError(('changed raster',s,key,i))
            data.append(np.packbits(ok))
        return np.concatenate(data),int(rec['valid'])
    waiting=tasks
    while waiting:
        remaining=[]
        for a,k in waiting:
            r=Path('scores')/s/f'{a}_{k}/summary.csv'
            if a!='plain' and not r.is_file():
                remaining.append((a,k))
                continue
            checks[a,k]=render_one(a,k)
        if remaining:
            logs=Path(os.environ['BASE'])/'log'
            if len(waiting)==len(remaining) and len(list(logs.glob('sgo_score_*.exit')))==5 and len(list(logs.glob('sgo_syncscore_*.exit')))==2 and len(list(logs.glob('sgo_newscore_*.exit')))==2:
                if any(not Path(f'scores/{s}/{a}_{k}/summary.csv').exists() for a,k in remaining):raise ValueError(remaining)
            time.sleep(6)
        waiting=remaining
    for a,k in tasks:
        if a=='plain':continue
        for ref in ['plain','joint','dual']:
            if a==ref:continue
            q,n=checks[a,k]
            for seed in (SEEDS if k==0 and ref!='plain' else (k,)):
                base,v=checks[ref,seed if ref!='plain' else 0]
                assert n==v
                benefit=int(np.unpackbits(q&~base).sum())
                damage=int(np.unpackbits(base&~q).sum())
                details.append(dict(scene=s,arm=a,seed=k,reference=ref,base_seed=seed if ref!='plain' else 0,
                                    valid=n,corrected=benefit,damaged=damage,net=benefit-damage,
                                    positive_pp=100*benefit/n,negative_pp=100*damage/n,net_pp=100*(benefit-damage)/n))
    publish(Path('output'),'gains_'+s,details)
    print(s,len(details),flush=True)


if __name__=='__main__':run(sys.argv[1])
