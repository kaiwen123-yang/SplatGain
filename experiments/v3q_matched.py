"""Same ordinary history. Replay the exact same retained action under zero and full camera steps."""
import sys,os
from pathlib import Path
import numpy as np
import cv2,torch
from experiments.v3q_protocol import DATA,SCENES,PUB,TRAIN,sequence,read,publish
from experiments.v3q_stream import model,stats
from experiments.v3p_protocol import get
from experiments.v3p_act import cached,apply,observe
from experiments.v3p_forks import support,rollout,request,contrast
from splatgain.v3p_rays import camera,G
from splatgain.v3_learn_data import packed
from splatgain.v3q_policy import held,action,accepted,fit,realize,charge,key,SEEDS,SKIP

CASES=[('direct',0),('skipdirect',0),('freezedirect',0)]+[(a,k) for k in SEEDS for a in
        ('joint','mlp','additive','static','freeze','skip','skipmlp','blind','fullstep')]


@torch.inference_mode()
def run(s,nets):
    stamp,seq=sequence(s)
    q=[v for v in read(DATA/f'output/prefix_{s}.csv') if v['role']=='diagnostic']
    rows=[]
    for r in q:
        i=int(r['index'])
        state,raw=get(s,i,'diagnostic')
        p=cached(s,i,raw)
        assert raw['meta']['track']==stamp
        later=[seq[t] for t in raw['later']]
        guard=held(packed(state.field),p,later[0])
        views=support(state,p.x,later)
        other=request(state,p.x,later[1])
        empty=torch.full((G,),-1,dtype=torch.long)
        ref,z=rollout(state,p,empty,torch.zeros(G,9),later,views,other,True)
        for a,k in CASES:
            net=nets.get((key(a),k))
            plan,params=action(p,a,net)
            stage=fit(p,a,plan,params,guard)
            live=apply(state,p.x,stage)
            obs=observe(state,live,p.x,camera(later[0],stage['delta']),later[1]) if charge(plan) else torch.zeros(G,2)
            keep=accepted(p,a,net,plan,obs)
            chosen=fit(p,a,keep,params,guard)
            stats(a,plan,keep,stage,chosen,obs,False)
            tests=[(a,chosen['pose'])]
            if a=='joint':
                tests.extend([('locked',torch.zeros(6)),('uncut',realize(p,keep,params)['pose'])])
            for label,pose in tests:
                outcome,ledger=rollout(state,p,keep,params,later,views,other,force=pose)
                for h,fx in zip((4,8),contrast(ref,outcome),strict=True):
                    rows.append(dict(scene=s,index=i,arm=label,seed=k,h=h,writes=charge(plan),retained=charge(keep),
                         children=int((keep>=4).sum()),valid=int(fx[6]),correct=int(fx[0]),damage=int(fx[1]),
                         gain_m=float(fx[2]-fx[3]),color=float(fx[4]-fx[5]),mm=ledger['shift'],
                         secondary=ledger['written'],secondary_ref=z['written'],later_births=ledger['births']-z['births'],
                         child_hits=ledger['child_hits']))
        print(s,i,len(rows),flush=True)
    assert len(rows)==8*36*2
    publish(DATA/'output','matched_'+s,rows)


def collect():
    summary=[]
    for s in SCENES:
        rows=read(DATA/f'output/matched_{s}.csv')
        assert len(rows)==576 and len({(r['index'],r['arm'],r['seed'],r['h']) for r in rows})==576
        for i in set(r['index'] for r in rows):
            for h in ('4','8'):
                block=[v for v in rows if v['index']==i and v['h']==h]
                assert len(block)==36 and len({v['valid'] for v in block})==1
                assert all((v['writes'],v['retained'])==('64','48') for v in block if v['arm'] not in SKIP)
        for a in sorted(set(r['arm'] for r in rows)):
            for h in ('4','8'):
                z=[v for v in rows if v['arm']==a and v['h']==h]
                def total(t):return sum(float(v[t]) for v in z)
                n=total('valid')
                assert n>0
                summary.append(dict(scene=s,arm=a,h=h,windows=len(z),valid=int(n),empty=sum(v['valid']=='0' for v in z),
                    corrected=100*total('correct')/n,damaged=100*total('damage')/n,net_pp=100*(total('correct')-total('damage'))/n,
                    gain_cm=100*total('gain_m')/n,**{k:total(k)/len(z) for k in
                    ['writes','retained','children','mm','secondary','secondary_ref','child_hits']}))
    publish(PUB,'matched',summary)
    for a in sorted(set(r['arm'] for r in summary)):
        print(a,*[round(float(np.mean([r[t] for r in summary if r['scene'] not in TRAIN and r['arm']==a and r['h']==h])),6)
                  for h in ('4','8') for t in ('net_pp','damaged','gain_cm','retained')])


if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='collect':collect()
    else:
        torch.cuda.set_per_process_memory_fraction(.045)
        nets={(a,k):model(a,k)[0] for a in ('joint','mlp','additive','static') for k in SEEDS}
        for s in sys.argv[1:]:run(s,nets)
