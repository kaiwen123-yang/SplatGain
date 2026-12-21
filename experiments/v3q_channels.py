"""Audit an intervention on the interaction channels of the very same weights."""
from pathlib import Path
import sys,os
import numpy as np
import torch
from experiments.v3q_protocol import DATA,PUB,SCENES,TRAIN,read,publish
from experiments.v3q_stream import model
from experiments.v3p_act import cached
from splatgain.v3q_policy import allocate,SEEDS
from splatgain.v3p_solve import realize


@torch.inference_mode()
def run(a,k):
    net,sha=model(a,k)
    rows=[]
    for s in SCENES:
        for v in read(DATA/f'output/prefix_{s}.csv'):
            if v['role']!='diagnostic':continue
            i=int(v['index'])
            x=torch.load(DATA/f'prefix/{s}/{i}.pt',weights_only=True,map_location='cpu')
            p=cached(s,i,x)
            values={name:b.cuda() for name,b in p.inputs.items()}
            score,params,_,_,effects=net(values)
            full=allocate(score.cpu(),p.inputs['legal'])
            # Only mask the explicit interaction inputs and outputs. Preserve all fitted weights.
            net.cfg['arm']='additive'
            try:limited=net(values)[0]
            finally:net.cfg['arm']=a
            off=allocate(limited.cpu(),p.inputs['legal'])
            assert int((full>=0).sum())*2+int((full>=4).sum())==64
            r=realize(p,full,params.cpu())
            u=realize(p,full,torch.zeros_like(params.cpu()))
            # Labels opened after both choices. They were recorded on the common analytic support.
            study=torch.load(DATA/f'labels/{s}/{i}.pt',weights_only=True,map_location='cpu')
            ids=torch.where(study['keep']>=4)[0]
            pred=effects.cpu()[ids,study['keep'][ids],3]
            trials=study['trials']
            y0,g,c,child,both=[t[1].sum(0)[ids] for t in trials]
            interaction=c+child-g-both
            ok=(trials[0][3].sum(0)[ids]>0)&(interaction.abs()>.01)
            rows.append(dict(scene=s,index=i,arm=a,seed=k,model=sha,changed=int((full!=off).sum()),
                         location=int(((full>=0)!=(off>=0)).sum()),proposal=int((full!=off).any()),
                         common_pose_delta_mm=1000*float(np.linalg.norm(r['delta'][:3]-u['delta'][:3])),
                         tests=int(ok.sum()),correct=int(((pred*interaction>0)&ok).sum()),
                         positive=int(((interaction>0)&ok).sum())))
    assert len(rows)==56
    publish(DATA/'output',f'channel_{a}_{k}',rows)


def collect():
    q=sum([read(DATA/f'output/channel_{a}_{k}.csv') for a in ('joint','mlp') for k in SEEDS],[])
    assert len(q)==336
    publish(PUB,'channels',q)
    for a in ('joint','mlp'):
        for dev in (True,False):
            part=[v for v in q if v['arm']==a and (v['scene'] not in TRAIN)==dev]
            print(a,dev,len(part),*[sum(int(v[t]) for v in part) for t in ('proposal','tests','correct','positive')])


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='collect':collect()
    else:
        a,k=sys.argv[1].split('_')
        run(a,int(k))
