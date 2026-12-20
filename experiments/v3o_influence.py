"""Leave one real scene or one held frame out. Equal weight per scene, then per seed."""
from pathlib import Path
from functools import lru_cache
import os
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3o_stream import SEEDS
from splatgain.v3_learn_data import DEV,TRAIN

DATA=Path(os.environ['DATA'])
PREV=Path(os.environ['PREV'])/'run'
PUB=Path('results/v3o')
GROUPS={'surface':['direct','mlp','joint','dual','go','plain','pair','blind','passive','local','shuffled','early'],
        'wait':['surface','directwait','mlpwait'],
        'dense':['densemlp','surface','direct'],
        'trust':['surface','directtrust','mlptrust'],
        'synchronized':['surface','trust','directsync','mlpsync'],
        'directtrust':['direct'],'mlptrust':['mlp'],
        'fixed_surface':['surface','trust','fixed_mlp','directtrust','fixed_plain'],
        'fixed_mlp':['mlp','mlptrust','directtrust','fixed_plain'],
        'fixed_plain':['plain','directtrust']}


@lru_cache(None)
def rows(s,a,k):
    root=DATA
    if a.startswith('fixed_'):
        root=DATA/'transfer'
        a={'fixed_surface':'trust','fixed_mlp':'mlptrust','fixed_plain':'plain'}[a]
    elif a=='plain':root=PREV
    if a in ('plain','go') or a.startswith('direct'):k=0
    d=root/'scores'/s/(a+'_'+str(k))
    rec,=read(d/'summary.csv')
    values=read(d/'per_view.csv')
    idx,valid,hit=np.array([[int(v[t]) for v in values] for t in ['index','valid','ok10']])
    assert len(idx)==int(rec['views']) and valid.sum()==int(rec['valid'])
    assert abs(100.*hit.sum()/valid.sum()-float(rec['ok10_pct']))<1e-8
    return rec['queries'],idx,valid,hit


def summarize(valid,difference):
    # average seed differences at each exact query, remove a query from all seeds together
    d=np.asarray(difference,dtype=np.float64).mean(0)
    v=np.asarray(valid,dtype=np.float64)
    assert d.shape==v.shape and len(v)>1 and np.all(v>0)
    base=100*d.sum()/v.sum()
    omitted=100*(d.sum()-d)/(v.sum()-v)
    return base,omitted


def run():
    detail=[]
    aggregate=[]
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for arm,controls in GROUPS.items():
            for control in controls:
                p=[]
                robust=[]
                all_seeds=[]
                for s in scenes:
                    delta=[]
                    for seed in SEEDS:
                        q,i,n,x=rows(s,arm,seed)
                        r,j,m,y=rows(s,control,seed)
                        assert q==r and np.array_equal(i,j) and np.array_equal(n,m)
                        delta.append(x-y)
                    d,loo=summarize(n,delta)
                    k=int(np.argmax(abs(loo-d)))
                    p.append(d)
                    robust.append(loo-d)
                    all_seeds.append(100*np.asarray(delta).sum(1)/n.sum())
                    detail.append(dict(split=split,arm=arm,control=control,scene=s,improvement_pp=d,
                              frames=len(i),positive_frames=int((np.mean(delta,0)>0).sum()),
                              negative_frames=int((np.mean(delta,0)<0).sum()),dominant_query=int(i[k]),
                              without_dominant=loo[k],loo_min=loo.min(),loo_max=loo.max()))
                full=float(np.mean(p))
                leave=(sum(p)-np.array(p))/(len(p)-1)
                z=full+np.concatenate(robust)/len(p)
                deterministic=arm in ('directtrust','fixed_plain')
                means=np.mean(all_seeds,axis=0)
                aggregate.append(dict(split=split,arm=arm,control=control,improvement_pp=full,
                          scene_wins=int((np.array(p)>0).sum()),scenes=len(p),seeds=1 if deterministic else len(SEEDS),
                          seeds_won=int((means[:1 if deterministic else len(SEEDS)]>0).sum()),
                          no_room=leave[scenes.index('1_room')] if '1_room' in scenes else '',
                          loo_scene_min=min(leave),loo_scene_max=max(leave),loo_frame_min=z.min(),loo_frame_max=z.max(),
                          omit_one_per_scene=full+np.mean([v[np.argmax(np.abs(v))] for v in robust])))
    paired={(x['split'],x['arm'],x['control']):float(x['improvement']) for x in read(PUB/'paired.csv')
            if x['metric']=='ok10_pct'}
    for r in aggregate:
        key=(r['split'],r['arm'],r['control'])
        if key in paired:assert abs(paired[key]-r['improvement_pp'])<1.e-8
        if key[0]=='dev':print(*key[1:],*[round(float(r[k]),6) for k in
           ['improvement_pp','no_room','loo_scene_min','loo_scene_max','loo_frame_min','loo_frame_max','omit_one_per_scene']])
    assert len(detail)==sum(map(len,GROUPS.values()))*7
    publish(PUB,'influence_scenes',detail)
    publish(PUB,'influence',aggregate)


if __name__=='__main__':run()
