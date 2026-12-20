"""A one-swap audit with a 63-edit common background and exactly 64 legal interventions."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from statistics import mean
import torch
import cv2
from splatgain.seedmap import SeedMap
from splatgain.v3j_learn import prepare
from splatgain.v3_learn_data import sensor_stream
from experiments.v3k_panel import inputs
from experiments.v3k_forks import rollout,panel,intervene,load
from experiments.v3h_stream_report import publish,read


def swap(direct,other,best,which,key):
    """No outcome or future witness is consulted to choose a swap."""
    plan=direct.clone()
    rng=np.random.default_rng(key)
    if which=='action':
        rows=torch.where((direct>0)&(other>0)&(direct!=other))[0]
        if not len(rows):return plan,[]
        j=int(rows[int(rng.integers(len(rows)))])
        plan[j]=other[j]
        changed=[j]
    elif which=='location':
        drop=torch.where((direct>0)&(other==0))[0]
        insert=torch.where((direct==0)&(other>0))[0]
        if len(drop)!=len(insert):raise ValueError('unequal slots')
        if not len(drop):return plan,[]
        i=int(drop[int(rng.integers(len(drop)))])
        j=int(insert[int(rng.integers(len(insert)))])
        plan[i]=0
        plan[j]=best[j]
        changed=[i,j]
    else:raise ValueError('unknown swap')
    if int((plan>0).sum())!=64 or int(((plan>0)&(direct==plan)).sum())!=63:
        raise ValueError('background was not fixed')
    return plan,changed


@torch.no_grad()
def evaluate(slot):
    data=inputs()
    frozen=load(Path('panel/plans.pt'))
    out=Path('single')
    out.mkdir(exist_ok=True)
    for scene in ('desk','xyz'):
        stream=dict(sensor_stream(Path('data'),'1_'+scene,Path('tracks')/('1_'+scene+'.csv'),train=False))
        src=load(Path('sources')/(scene+'.pt'))
        d=Path('frozen')/scene
        for r in read(d/'manifest.csv')[slot::6]:
            i=int(r['index'])
            model=SeedMap.load(d/f'map_{i}.npz')
            if model.fingerprint!=r['input_sha']:raise ValueError('prefix mismatch')
            later=[v for j,v in stream.items() if j>i and v is not None][:8]
            if len(later)<8:continue
            x,rev=data[scene,i]
            views=panel(model,x,later)
            f,props=prepare(x,rev)
            direct=frozen['direct',0][scene,i]
            best=f['direct'].masked_fill(~f['valid'],-torch.inf).argmax(1)+1
            def run(action):
                branch=intervene(model,x,props,action-1,src[i]['prior'])
                return rollout(branch,views,later,x['ids'].numpy())
            base,change,detail=run(direct)
            records=[]
            for kind in ['location','action']:
                for name in ['split','mlp']:
                    for seed in (11,29,47):
                        plan,changed=swap(direct,frozen[name,seed][scene,i],best,kind,10000*i+seed)
                        if not changed:
                            scores,count,readings=base,change,detail
                        else:
                            scores,count,readings=run(plan)
                        for k,(q,_,_,v) in enumerate(views):
                            mask=v['inside'].bool()&(v['obs'][...,3]>.12)
                            exposed=mask.any(1)
                            g=(base[k]-scores[k])*exposed
                            other=g.clone()
                            other[changed]=0.
                            assert detail[k][1]==readings[k][1]
                            records.append(dict(scene=scene,index=i,method=name,seed=seed,kind=kind,
                                edited=64,swapped=int(bool(changed)),step=q,seen=int(exposed.sum()),gain=float(g.sum()),
                                collateral=float(other.sum()),absolute=float(abs(g).sum()),side_abs=float(abs(other).sum()),
                                reassociated=int((count[:q-1]!=change[:q-1]).sum()),
                                ok10_net=readings[k][4]-detail[k][4],rays=detail[k][1]))
            publish(out,f'{scene}_{i}',records)
            print(scene,i,len(records),flush=True)


def summarize():
    rows=[r for f in sorted(Path('single').glob('*.csv')) for r in read(f)]
    if len(rows)!=30*2*2*3*4:raise ValueError('missing swaps')
    summary=[]
    for kind in ['location','action']:
        for name in ['split','mlp']:
            for q in [1,2,4,8]:
                g=[r for r in rows if r['method']==name and r['kind']==kind and int(r['step'])==q]
                if len(g)!=90 or {r['edited'] for r in g}!={'64'}:raise ValueError('unpaired intervention')
                def total(k):return sum(float(r[k]) for r in g)
                summary.append(dict(kind=kind,method=name,step=q,tests=len(g),changed=int(total('swapped')),
                    positive=sum(float(r['gain'])>1.e-6 for r in g),negative=sum(float(r['gain'])< -1.e-6 for r in g),
                    gain_per_window=total('gain')/len(g),ok10_net=int(total('ok10_net')),rays=int(total('rays')),
                    association_changes=int(total('reassociated')),other_abs_fraction=total('side_abs')/max(1.e-12,total('absolute'))))
    publish(Path('output'),'swap_detail',rows)
    publish(Path('output'),'swap_macro',summary)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--slot',type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if a.slot is None:summarize()
    else:evaluate(a.slot)
