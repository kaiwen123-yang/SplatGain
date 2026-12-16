"""Replay issued cameras and all historical corrections, withholding learned edits.

The cameras were produced with feedback, so this is an offline mediation check.
It is not an independent tracker or an online score.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from experiments.v3_bench import low, observation, pairs, read, save, setup, verify_track
from experiments.v3b_anchors import record
from splatgain.v3b_atlas import Atlas


def replay_seed(root,seq,trace,logs,info,name):
    atlas=Atlas.empty(int(info.get("window",16)))
    for r in read(logs/'writes.csv'):
        if r['integrated']=='0':
            continue
        i=int(r['index'])
        revisions={int(j):np.array(x) for j,x in json.loads(r['revisions']).items()}
        if any(j>=i for j in revisions):
            raise ValueError('noncausal correction')
        atlas,_=atlas.revise(revisions,info['anchors'])
        f=observation(root,seq[i],trace[i])
        atlas,_=atlas.integrate(i,low(f,f.pose))
        if int(r['epoch'])!=atlas.epoch:
            raise ValueError('epoch divergence')
    if atlas.model.frames!=int(info['integrations']):
        raise ValueError('changed sensor schedule')
    if name=='seed' and atlas.model.fingerprint!=info['sha']:
        raise ValueError('control hash drift')
    return atlas


def transplant(a):
    setup()
    scene=a.scene
    root=a.tum/('rgbd_dataset_freiburg'+scene)
    seq,_=pairs(root)
    for name in a.arms:
        logs=a.source/scene/name
        info,=read(logs/'done.csv')
        trace=verify_track(seq,read(logs/'track.csv'))
        dest=a.output/scene/name
        dest.mkdir(exist_ok=True,parents=True)
        if (dest/'summary.csv').exists():
            continue
        atlas=replay_seed(root,seq,trace,logs,info,name)
        save(dest/'maps.csv',[dict(scene=scene,arm=name,original=info['sha'],
                                    transplanted=atlas.model.fingerprint,points=len(atlas.uid))])
        record(root,seq,trace,atlas.model,dest,dict(scene=scene,arm=name),a.device)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--tum',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('work/system'))
    p.add_argument('--output',type=Path,default=Path('work/transplant'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--arms',nargs='+',default=['seed','geo','guard'])
    transplant(p.parse_args())
