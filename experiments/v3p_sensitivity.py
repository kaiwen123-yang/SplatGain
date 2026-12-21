"""Delete each query and scene, and attribute changes under the actual common-pose replay."""
from pathlib import Path
from functools import lru_cache
import os,csv,sys
import numpy as np
from experiments.v3h_stream_report import read,publish
from splatgain.v3_learn_data import DEV,TRAIN

DATA=Path(os.environ['DATA'])
PUB=Path('results/v3p')


@lru_cache(None)
def raw(s,a,k):
    rows=read(DATA/f'scores/{s}/{a}_{k}/per_view.csv')
    return np.array([[int(q[t]) for q in rows] for t in ('index','valid','ok10','miss','edge','edge10')])


def influence():
    cells=read(PUB/'tum.csv')
    ids={(r['scene'],r['arm'],r['seed']) for r in cells}
    pairs=[r for r in read(PUB/'paired.csv') if r['metric']=='ok10_pct']
    results=[]
    for r in pairs:
        scenes=DEV if r['split']=='dev' else TRAIN
        a,b=r['arm'],r['control']
        full=[]
        omitted=[]
        extreme=[]
        wins=losses=queries=0
        for s in scenes:
            delta=[]
            for k in ['11','29','47']:
                v,w=[raw(s,key,k if (s,key,k) in ids else '0') for key in (a,b)]
                assert np.array_equal(v[[0,1,4]],w[[0,1,4]])
                delta.append(v[2]-w[2])
            d=np.mean(delta,0)
            n=v[1].sum()
            wins+=int((d>0).sum())
            losses+=int((d<0).sum())
            queries+=len(d)
            score=100*d.sum()/n
            without=100*(d.sum()-d)/(n-v[1])
            full.append(score)
            omitted.extend((without-score).tolist())
            extreme.append(float(without[np.argmax(abs(without-score))]))
        total=float(np.mean(full))
        assert abs(total-float(r['improvement']))<1.e-8
        loo=total+np.array(omitted)/len(scenes)
        results.append(dict(split=r['split'],arm=a,control=b,improvement=total,views=queries,won=wins,lost=losses,
              same=queries-wins-losses,loo_scene_min=r['loo_min'],loo_scene_max=r['loo_max'],
              loo_frame_min=loo.min(),loo_frame_max=loo.max(),no_dominant=np.mean(extreme),
              no_room=r['no_room'],scene_wins=r['scene_wins'],seeds_won=r['seeds_won'],stable=r['stable']))
    publish(PUB,'influence',results)
    print('sensitivity',len(results))
    for t in results:
        if t['split']=='dev' and t['arm'] in ['coupled','adaptive','revisit'] and t['control'] in [
             'direct','mlp','surface','flexdirect','flexmlp','revisitmlp','coupled']:
            print(t['arm'],t['control'],*[round(float(t[k]),6) for k in ['improvement','loo_scene_min','loo_frame_min','loo_frame_max','stable']])


def budget():
    results=[]
    for r in read(PUB/'tum.csv'):
        s,a,k=r['scene'],r['arm'],r['seed']
        if not r['writes']:continue
        p=DATA/f'maps/{s}/{a}_{k}'
        ev=read(p/'events.csv')
        active=ev[:-1]
        assert len(active)==int(r['windows'])-1
        with np.load(p/'motion.npz') as z:
            pose=z['final']
            assert np.isfinite(pose).all()
            assert np.linalg.norm(pose.reshape(-1,2,3),axis=2).max()<1.00001
            assert np.allclose(np.linalg.norm(pose[:,:3],axis=1)*3,[float(e['shift_mm']) for e in ev],atol=1.e-5)
        def t(name):return sum(int(e[name]) for e in active)
        results.append(dict(scene=s,arm=a,seed=k,mature=len(active),initial=t('writes'),initial_old=t('initial_old'),
                initial_new=t('initial_new'),retained=t('retained'),old=t('old'),new=t('new'),no_new=sum(int(e['new'])==0 for e in active),
                old_moved=t('old_moved'),children_moved=t('children_moved'),restored=t('source_undo'),
                accepted=t('shifted'),above_limit=sum(float(e['shift_mm'])>3.00001 for e in active),
                saturated=sum(float(e['shift_mm'])>2.9999 for e in active),positive_drop=t('positive_rolled'),
                harmful_keep=t('negative_kept'),mean_mm=np.mean([float(e['shift_mm']) for e in active]),
                last_writes=int(ev[-1]['writes']),all_children=int(r['new']),reobserved=int(r['child_reobserved'])))
    assert not sum(r['above_limit'] for r in results)
    publish(PUB,'mechanism',results)
    for a in ['coupled','direct','mlp','freeze','old','revisit','adaptive','flexmlp','flexdirect','freebirth','guard']:
        part=[r for r in results if r['arm']==a and r['scene'].startswith('1_')]
        if part:print(a,*[sum(r[q] for r in part) for q in ['mature','accepted','saturated','new','reobserved','all_children','positive_drop','harmful_keep']])


if __name__=='__main__':
    influence()
    budget()
