"""Isolate objective matching from attention, and test the same comparison after a paired reorder."""
import csv,gzip,hashlib,os
from pathlib import Path
from statistics import mean
import numpy as np
from experiments.v3u_forks import PUB,DATA,read,publish,digest,SCENES
from experiments.v3q_report import quota
from experiments.v3r_report import pairs,FIELDS,DEV,TRAIN
from experiments.v3l_score import measured,query_list

SEEDS=(11,29,47)
ALT=(71,89,107)
B=DATA.parent
TAG='noregret'
MAPPING={'base_t':('run',SEEDS),'base_m':('matchpool',SEEDS),
         'shuffle_t':('reshuffle',ALT),'shuffle_m':('matchpool',ALT)}
def fit_receipts():
    out=[]
    curves=PUB/'repeat_curves'
    curves.mkdir(exist_ok=True)
    matched={}
    for a,(family,ids) in MAPPING.items():
        for k,order in zip(SEEDS,ids,strict=True):
            p=B/f'{family}/fit/{TAG}_{order}'
            r,=read(p/'receipt.csv')
            assert digest(p/'model.pt')==r['model'] and digest(p/'steps.csv')==r['trace']
            assert digest(p/'calibration.npz')==r['folds'] and int(r['parameters'])==43572245
            history=[x['order'] for x in read(p/'steps.csv')]
            assert len(history)==864
            if order in matched:assert history==matched[order]
            matched[order]=history
            if a=='base_t':continue
            verified,=read(p/'configuration.csv')
            assert digest(Path(__file__).with_name('v3u_repeat.py'))==verified['source']
            assert (int(verified['order_seed']),int(verified['parent_seed']))==(order,k)
            assert (a.endswith('_m'))==(verified['kind']=='mlp')
            asset=curves/f'{a}_{k}.csv.gz'
            asset.write_bytes(gzip.compress((p/'steps.csv').read_bytes(),mtime=0))
            assert hashlib.sha256(gzip.decompress(asset.read_bytes())).hexdigest()==r['trace']
            out.append(dict(trial=a,parent_seed=k,kind=verified['kind'],factory=verified['source'],**r))
    assert len(out)==9 and all(matched[i]!=matched[j] for i,j in zip(SEEDS,ALT))
    publish(PUB,'repeat_models',out)

def run():
    os.chdir(DATA)
    fit_receipts()
    rows=[];frames={};summary=[]
    pop=np.array([t.bit_count() for t in range(256)])
    for s in SCENES:
        base=Path(os.environ['VR'])/f'run/scores/{s}/plain_0'
        plain=np.fromfile(base/'correct.bin','u1')
        direct,=read(DATA/f'scores/{s}/anchor_0/summary.csv')
        interior=[]
        for i,q in query_list(s):
            if q.pose is None:continue
            edge=measured(q)[2]
            interior.append(np.packbits(~edge))
        mask=np.concatenate(interior)
        n=int(direct['valid'])
        assert mask.shape==plain.shape
        tasks=[(a,folder,TAG,k,t) for a,(folder,order) in MAPPING.items() for k,t in zip(SEEDS,order,strict=True)]
        tasks+=[('ddd','run','anchor',0,0)]+[('pool','run','pool',k,k) for k in SEEDS]
        for a,folder,model,parent,k in tasks:
            path=B/f'{folder}/scores/{s}/{model}_{k}'
            r,=read(path/'summary.csv')
            assert all(r[name]==direct[name] for name in ('valid','views','queries','track','writes','gsplat','planned','missing'))
            px=np.fromfile(path/'correct.bin','u1')
            assert px.shape==plain.shape and abs(100*pop[px].sum()/n-float(r['ok10_pct']))<1.e-7
            imgs=read(path/'per_view.csv')
            frames[s,a,parent]=np.array([[int(q[t]) for q in imgs] for t in ('valid','ok10')])
            source=B/f'{folder}/maps/{s}/{model}_{k}'
            info,=read(source/'sealed.csv')
            assert info['output_sha']==r['map_sha']
            if model==TAG:
                rec,=read(B/f'{folder}/fit/{model}_{k}/receipt.csv')
                assert info['model']==rec['model']
            events=read(source/'events.csv')
            with np.load(source/'edit.npz') as f:quota(model,f['actions'],f['kept'],events)
            rows.append(dict(scene=s,arm=a,seed=parent,order=k,field=info['output_sha'],views=int(r['views']),
                 activated=sum(v['selected']!='D' for v in events),**{key:float(r[key]) for key in FIELDS[:-2]},
                 fix_pp=100*pop[px&~plain].sum()/n,harm_pp=100*pop[~px&plain].sum()/n,
                 interior_harm=100*pop[~px&plain&mask].sum()/pop[mask].sum()))
    assert len(rows)==112
    for part,scenes in [('dev',DEV),('training',TRAIN)]:
        for a in [*MAPPING,'ddd','pool']:
            q=[r for r in rows if r['arm']==a and r['scene'] in scenes]
            summary.append(dict(split=part,arm=a,activated=sum(t['activated'] for t in q),
                **{k:mean(t[k] for t in q) for k in (*FIELDS,'interior_harm')}))
    contrasts=list(pairs(rows,frames,dict(base_t=['ddd','pool','base_m'],
                   shuffle_t=['ddd','shuffle_m','base_t'],base_m=['ddd'],shuffle_m=['ddd'])))
    publish(PUB,'repeat_tum',rows)
    publish(PUB,'repeat_macro',summary)
    publish(PUB,'repeat_paired',contrasts)
    for r in contrasts:
        if r['split']=='dev' and r['metric']=='ok10_pct':
            print(r['arm'],r['control'],r['improvement'],r['wins'],r['stable'])
if __name__=='__main__':run()
