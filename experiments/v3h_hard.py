"""Actual v3h map writes on the original 33 held development prefixes."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import torch
from experiments.v3g_hard import rerender, gate
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packed, project, sensor_stream, visibility, write_ready
from splatgain.v3b_learn import support


@torch.no_grad()
def run(scene,root,track,folder,predictions,out):
    torch.set_num_threads(1)
    with (folder/'manifest.csv').open() as f:
        windows=list(csv.DictReader(f))
    if len(windows)!={'desk':14,'xyz':19}[scene] or not (predictions/'done').exists():
        raise ValueError('incomplete inputs')
    proposals={}
    for file in sorted(predictions.glob('*.pt')):
        r=torch.load(file,weights_only=True,map_location='cpu')
        arm,seed=r['arm'],r['seed']
        if (arm,seed) in proposals or len(r['outputs'])!=33:
            raise ValueError('wrong proposal file')
        proposals[arm,seed]=r['outputs']
    if len(proposals)!=18:
        raise ValueError('incomplete design')
    observations=dict(sensor_stream(root,'1_'+scene,track,train=False))
    rows=[]
    for window in windows:
        i=int(window['index'])
        m=SeedMap.load(folder/f'map_{i}.npz')
        x=torch.load(folder/f'proposals_{i}.pt',weights_only=True,map_location='cpu')['x']
        if (m.fingerprint!=window['input_sha'] or
                sha256(x['ids'].numpy().tobytes()).hexdigest()!=window['ids_sha']):
            raise ValueError('wrong source')
        actions={}
        for (arm,seed),data in proposals.items():
            rec=data[scene,i]
            if (rec['identity'],rec['prefix'])!=(window['ids_sha'],window['input_sha']):
                raise ValueError('mismatched prefix')
            for tag,proposal in rec['plans'].items():
                points,act,_=gate(x,proposal)
                actions[tag,seed]=(points,act,int(proposal['defer'].sum()))
        if len(actions)!=33:
            raise ValueError('incomplete paired decision set')
        p=packed(m.field)
        evidence=[]
        for step in (1,2,4):
            f=observations.get(i+8*step)
            if f is None:
                continue
            centers=project(p,f)[0][x['ids'].numpy()]
            v=visibility(p,x['ids'].numpy(),f)
            evidence.append((f,centers,v,rerender(p,f,centers,v)))
        seen=torch.stack([support(v) for _,_,v,_ in evidence])
        for (tag,seed),(points,act,deferred) in actions.items():
            logits=torch.nn.functional.one_hot(act,4).float()
            edited,_,counts=write_ready(m,x,points,logits,max_splits=16)
            q=packed(edited.field)
            gains=torch.stack([b-rerender(q,f,centers,v) for f,centers,v,b in evidence])
            g=(gains*seen).sum(0)/seen.sum(0).clamp_min(1)
            if not torch.isfinite(g).all():
                raise ValueError('nonfinite')
            reference=actions['joint',seed][1]
            rows.append(dict(scene='1_'+scene,index=i,method=tag,seed=seed,valid=int(seen.any(0).sum()),
                             **counts,deferred=deferred,changed=int((act!=reference).sum()),
                             gain_sum=float(g.sum()),harm=int((g< -1.e-6).sum()),repair=int((g>1.e-6).sum())))
        print(scene,i,len(rows),flush=True)
    with out.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',choices=('desk','xyz'))
    for k in ('root','track','folder','predictions','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
