"""Audit the measured intervention effects without treating correlated probes as independent scenes."""
from pathlib import Path
import torch
import numpy as np
from splatgain.v3_learn_data import TRAIN
from experiments.v3h_stream_report import read,publish


def records(root,scene):
    for row in read(root/'cache'/scene/'checked.csv'):
        i=int(row['index'])
        record=torch.load(root/'trace'/scene/f'{i}.pt',weights_only=True,map_location='cpu')
        fork=torch.load(root/'forks'/scene/f'{i}.pt',weights_only=True,map_location='cpu')
        x=torch.load(root/'cache'/scene/f'{i:06}.pt',weights_only=True,map_location='cpu')['sensor']
        if (record['uid']!=row['ids_sha'] or fork['uid']!=record['uid'] or fork['source']!=row['track_sha']
                or fork['future']!=record['future'] or min(record['future'])<=i or not record['branches']
                or record['scene']!=scene or (record['base']>=0).sum()!=64):
            raise ValueError('unpaired record')
        selected=set()
        for b in record['branches']:
            j=b['index']
            if (j in selected or x['ids'][j]!=b['uid'] or b['current']!=record['base'][j]
                    or b['other']==b['current'] or not fork['features']['valid'][j,b['other']]
                    or b['delta'][:,0].tolist()!=fork['horizons'] or not torch.isfinite(b['delta']).all()):
                raise ValueError('bad action provenance')
            selected.add(j)
        yield record,fork,x


def audit(root,out):
    rows=[]
    for scene in TRAIN:
        items=list(records(root,scene))
        if len(items)!=96:raise ValueError('missing trace')
        branches=[b for r,_,_ in items for b in r['branches']]
        for t in (1,2,4,8):
            pairs=[(d,e) for b in branches for d,e in zip(b['delta'].numpy(),b['events'],strict=True) if e['h']==t]
            a=np.stack([d for d,_ in pairs])
            counts={k:sum(e[k] for _,e in pairs) for k in ('occlusion','reorder','rematched','birth_changes','stencils')}
            rows.append(dict(scene=scene,prefixes=len(items),h=t,probes=len(pairs),affected=int((a[:,3]>1e-5).sum()),
                spill=int((a[:,4]>1e-5).sum()),improved=int((a[:,1]>1e-5).sum()),worse=int((a[:,1]<-1e-5).sum()),
                absolute=a[:,3].sum(),outside=a[:,4].sum(),explained=a[:,5].sum(),**counts))
        d=np.stack([v.numpy() for b in branches for v in b['delta']])
        print(scene,len(branches),len(d),d[:,4].sum()/d[:,3].sum(),d[:,5].sum()/d[:,3].sum(),
              'sign_flips',sum(int(b['delta'][0,1]*b['delta'][-1,1]<-1.e-8) for b in branches),flush=True)
    publish(out,'traces',rows)


if __name__=='__main__':
    import os
    audit(Path(os.environ['DATA']),Path('results/v3l'))
