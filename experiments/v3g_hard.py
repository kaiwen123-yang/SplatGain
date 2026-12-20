"""Actual topology writes on sealed v3b fr1 prefixes; score fixed future rays.

No GPU. The nearest-16 conditional rendering here re-associates after editing
but is NOT an exact global renderer. No query image or pose is opened.
"""
import csv
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
import torch

from splatgain.seedmap import SeedMap
from splatgain.v3_learn import composite, proposal, raster
from splatgain.v3_learn_data import packed, project, sensor_stream, visibility, write_ready
from splatgain.v3b_learn import cost, support


def gate(x, record):
    """Resolve the original split quota before any veto, never refill."""
    out = SimpleNamespace(**record)
    values = proposal(x,out)
    logits = out.logits
    act = logits.argmax(1)
    idx = torch.where(act==3)[0]
    if len(idx)>16:
        order = torch.argsort(logits[idx,3]-logits[idx,:3].amax(1),descending=True,stable=True)
        act[idx[order[16:]]] = 1

    def improvement(v):
        keep = cost(composite(x['p'],v)[0],v)
        losses = torch.stack([keep]+[cost(composite(values,v,op)[0],v)
                                    for op in ('edit','drop','split')],1)
        return keep-losses.gather(1,act[:,None]).flatten()
    mask = support(x['cur']) & (improvement(x['cur'])>0.)
    mask &= ~support(x['old']) | (improvement(x['old'])>=0.)
    return values, act, torch.where(mask,act,torch.zeros_like(act))


def matched(act, filtered, born, seed):
    """Random thinning, stratified on action class and birth status."""
    rng = np.random.default_rng(seed)
    out = torch.zeros_like(act)
    for k in (1,2,3):
        for b in (False,True):
            pool = torch.where((act==k)&(born==b))[0].numpy()
            n = int(((filtered==k)&(born==b)).sum())
            if n:
                out[rng.choice(pool,n,replace=False)] = k
    return out


def rerender(p, frame, centers, v):
    # Select again on a fixed image grid, including both children and replacements.
    uv,z = project(p,frame)
    h,w = frame.size
    keep = np.flatnonzero((z>.05)&(uv[:,0]>-8)&(uv[:,0]<w+8)&(uv[:,1]>-8)&(uv[:,1]<h+8))
    if len(keep)<16:
        raise ValueError('too few visible points')
    ind = keep[cKDTree(uv[keep]).query(centers,k=16)[1]]
    ids = np.take_along_axis(ind,np.lexsort((ind,z[ind]),axis=1),axis=1)
    views = dict(v,uv=v['uv'].repeat_interleave(16,0))
    a = raster(p[ids.ravel()],views).reshape(len(ids),16,4,5)
    tr = torch.cumprod(1-a[...,4:],dim=1)
    return cost(a[:,0]+(a[:,1:]*tr[:,:-1]).sum(1),v)


@torch.no_grad()
def run(scene, root, track, folder):
    if scene not in ('1_xyz','1_desk'):
        raise ValueError('development only')
    torch.set_num_threads(1)
    with (folder/'manifest.csv').open() as f:
        windows = list(csv.DictReader(f))
    with (folder/'scores.csv').open() as f:
        hashes = {(int(r['index']),r['arm']):r['output_sha']
                  for r in csv.DictReader(f) if r['readout']=='raw'}
    obs = dict(sensor_stream(root,scene,track,train=False))
    writer = None
    for row in windows:
        i = int(row['index'])
        m = SeedMap.load(folder/f'map_{i}.npz')
        frozen = torch.load(folder/f'proposals_{i}.pt',weights_only=True,map_location='cpu')
        x = frozen['x']
        if (row['scene']!=scene or m.fingerprint!=row['input_sha'] or
                sha256(x['ids'].numpy().tobytes()).hexdigest()!=row['ids_sha']):
            raise ValueError('source mismatch')
        # Both branches are decided before accessing later observations for scoring.
        sealed = []
        for method in ('geo','mlp','plain'):
            for seed in (11,29,47):
                label = f'{method}_{seed}'
                values, original, filtered = gate(x,frozen['arms'][label]['data'])
                controls = [matched(original,filtered,x['meta'][:,0].bool(),[i,seed,k])
                            for k in (11,29,47)]
                for veto,act in enumerate((original,filtered,*controls)):
                    sealed.append((method,seed,label,veto,values,act))
        p = packed(m.field)
        future = []
        for step in (1,2,4):
            frame = obs.get(i+8*step)
            if frame is None:
                continue
            centers = project(p,frame)[0][x['ids'].numpy()]
            v = visibility(p,x['ids'].numpy(),frame)
            future.append((frame,centers,v,rerender(p,frame,centers,v)))
        if not future:
            raise ValueError('missing all witnesses')
        seen = torch.stack([support(v) for _,_,v,_ in future])
        for method,seed,label,veto,values,act in sealed:
            logits = torch.nn.functional.one_hot(act,4).float()
            edited,_,counts = write_ready(m,x,values,logits,max_splits=16)
            if not veto and edited.fingerprint!=hashes[i,label]:
                raise ValueError(('original hard write changed',scene,i,label))
            q = packed(edited.field)
            gains = torch.stack([base-rerender(q,frame,centers,v)
                                 for frame,centers,v,base in future])
            g = (gains*seen).sum(0)/seen.sum(0).clamp_min(1)
            if not torch.isfinite(g).all():
                raise ValueError('nonfinite')
            result = dict(scene=scene,index=i,method=method,seed=seed,veto=veto,
                          sites=len(g),valid=int(seen.any(0).sum()),**counts,
                          gain_sum=float(g.sum()),harm=int((g< -1.e-6).sum()),
                          repair=int((g>1.e-6).sum()))
            if writer is None:
                writer = csv.DictWriter(sys.stdout,fieldnames=list(result),lineterminator='\n')
                writer.writeheader()
            writer.writerow(result)
        sys.stdout.flush()


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))
