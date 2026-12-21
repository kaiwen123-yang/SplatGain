"""Within the same weights, intercept the solved precision head on the non-fit prefixes."""
import sys,os
from pathlib import Path
import torch
import numpy as np
from experiments.v3p_protocol import read,publish,SCENES,DATA,PUB
from experiments.v3p_stream import model,policy,SEEDS
from experiments.v3p_act import cached
from splatgain.v3p_solve import realize


@torch.inference_mode()
def test(a,k):
    net,signature=model(a,k)
    rows=[]
    for s in SCENES:
        inputs=[p for p in read(DATA/f'output/prefix_{s}.csv') if p['role']=='diagnostic']
        for v in inputs:
            i=int(v['index'])
            rec=torch.load(DATA/f'prefix/{s}/{i}.pt',weights_only=True,map_location='cpu')
            assert rec['meta']['state']==v['state']
            group=cached(s,i,rec)
            p,w=policy(group,net,a)
            actual=realize(group,p,w)
            neutral=realize(group,p,torch.zeros_like(w))
            hook=net.precision.register_forward_hook(lambda module,args,result:torch.zeros_like(result))
            try:q,fixed=policy(group,net,a)
            finally:hook.remove()
            assert not fixed.any() and w.abs().max()>0
            dpos=1000.*np.linalg.norm((actual['delta']-neutral['delta'])[:3])
            rot=np.rad2deg(np.linalg.norm((actual['delta']-neutral['delta'])[3:]))
            diff=(actual['shift']-neutral['shift']).abs()
            born=(actual['growth']-neutral['growth']).abs()
            rows.append(dict(scene=s,index=i,arm=a,seed=k,model=signature,
                   actual_camera_mm=1000*np.linalg.norm(actual['delta'][:3]),
                   same_plan_camera_delta_mm=dpos,same_plan_rotation_delta_deg=rot,
                   old_changed=int((diff>1.e-7).sum()),child_changed=int((born>1.e-7).sum()),
                   old_mean_delta_mm=float(diff.mean()*1000),child_mean_delta_mm=float(born.mean()*1000),
                   decision_changed=int((p!=q).sum()),sites_changed=int(((p>=0)!=(q>=0)).sum()),
                   alternative_changed=int(((p>=0)&(q>=0)&(p!=q)).sum())))
    assert len(rows)==56
    publish(DATA/'output',f'probe_{a}_{k}',rows)


def collect():
    results=[]
    for a in ('coupled','mlp'):
        for k in SEEDS:results.extend(read(DATA/f'output/probe_{a}_{k}.csv'))
    assert len(results)==336
    for a in ('coupled','mlp'):
        for split in ('dev','training'):
            q=[r for r in results if r['arm']==a and r['scene'].startswith('1_')==(split=='dev')]
            print(a,split,len(q),*[sum(float(r[t])>1.e-5 for r in q) for t in
              ['decision_changed','sites_changed','same_plan_camera_delta_mm','old_changed','child_changed']],
              *[round(float(np.mean([float(r[t]) for r in q])),6) for t in
              ['same_plan_camera_delta_mm','old_mean_delta_mm','child_mean_delta_mm']])
    publish(PUB,'precision_probe',results)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='collect':collect()
    else:
        a,k=sys.argv[1].split('_')
        test(a,int(k))
