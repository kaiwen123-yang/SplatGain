"""Seal full TUM trajectories on the original pixel denominators. No per-frame best model."""
import os,json
from statistics import mean
from pathlib import Path
import numpy as np
from experiments.v3t_stream import family,JOBS,DATA,ORDER,ARMS,SEEDS,read,digest,NAMES,checksum
from experiments.v3t_forks import PUB,publish
from experiments.v3r_report import DEV,TRAIN,pairs,FIELDS,quota

VR=Path(os.environ['VR'])/'run'
VS=Path(os.environ['VS'])/'run'
OLD=[('fusion',0),('go',0),('ddd',0)]+[(a,k) for a in ('ttt','mmm','joint') for k in SEEDS]
STORED=[(a,k) for a in ('snet','smlp') for k in SEEDS]
REF=OLD+STORED
def locate(a,k):
    key={'fusion':'plain','snet':'relation','smlp':'pool'}.get(a,a)
    root=VR if (a,k) in OLD else VS if (a,k) in STORED else DATA
    return root,key
def assess():
    rows=[];cost=[];frames={};seals=[]
    pop=np.array([v.bit_count() for v in range(256)])
    stamp=checksum()
    weights={(v['arm'],int(v['seed'])):v['model'] for v in read(PUB/'models.csv')}
    for s in ORDER:
        common=None
        left=np.fromfile(VR/f'scores/{s}/plain_0/correct.bin',dtype='u1')
        direct=np.fromfile(VR/f'scores/{s}/ddd_0/correct.bin',dtype='u1')
        for a,k in REF+JOBS:
            base,key=locate(a,k)
            sub=base/f'scores/{s}/{key}_{k}'
            r,=read(sub/'summary.csv')
            pix=np.fromfile(sub/'correct.bin',dtype='u1')
            raw=read(sub/'per_view.csv')
            valid=int(r['valid'])
            assert len(pix)==len(left) and int(pop[pix].sum())==sum(int(q['ok10']) for q in raw)
            assert abs(100*pop[pix].sum()/valid-float(r['ok10_pct']))<1.e-7
            f=np.array([[int(v[j]) for v in raw] for j in ('valid','ok10')])
            frames[s,a,k]=f
            same=[r[j] for j in ('planned','missing','views','queries','writes','track','gsplat','valid')]+[(q['index'],q['valid']) for q in raw]
            if common is None:common=same
            assert same==common and s==r['scene'] and r['arm']==key and k==int(r['seed'])
            def flips(p):return int(pop[pix&~p].sum()),int(pop[~pix&p].sum())
            fix,harm=flips(left)
            up,down=flips(direct)
            rows.append(dict(scene=s,arm=a,seed=k,views=len(raw),**{q:float(r[q]) for q in FIELDS[:-2]},
                     fix_pp=100*fix/valid,harm_pp=100*harm/valid,vs_D_fixed=up,vs_D_harmed=down))
            if base!=DATA:continue
            src=DATA/f'maps/{s}/{a}_{k}'
            info=json.loads((src/'done.json').read_text())
            assert info['track_sha']==r['track'] and info['output_sha']==r['map_sha'] and info['writes']==int(r['writes'])
            assert info['policy']==stamp and info['model']==('direct' if a=='anchor' else weights[family(a),k])
            assert digest(src/'events.csv')==info['log'] and digest(src/'edit.npz')==info['edit']
            events=read(src/'events.csv')
            assert len(events)==info['writes']//2 and sum(int(v['tail']) for v in events)==1
            with np.load(src/'edit.npz') as z:
                quota(a,z['actions'],z['kept'],events)
                assert np.all(z['child'][:,1]>z['child'][:,2]) if len(z['child']) else True
                assert len(z['child'])==sum(int(v['new']) for v in events)
            if a=='anchor':assert np.array_equal(pix,direct)
            cost.append(dict(scene=s,arm=a,seed=k,windows=len(events),**{q:sum(int(t[q]) for t in events)
               for q in ('writes','retained','new','restored','negative_kept','positive_drop','refined','tail')},
               exposed=sum(int(u["edge_candidates"]) for u in events),changed=sum(int(u["changed"]) for u in events),**{x:sum(t['selected']==x for t in events) for x in NAMES}))
            seals.append(dict(scene=s,arm=a,seed=k,field=r['map_sha'],model=info['model'],track=r['track'],
                           queries=r['queries'],edits=info['edit'],events=info['log'],raster=r['gsplat']))
    assert len(seals)==196 and len(rows)==322
    modes=list(dict.fromkeys(t[0] for t in REF+JOBS))
    scene=[];macro=[]
    for s in ORDER:
        for a in modes:
            q=[r for r in rows if r['scene']==s and r['arm']==a]
            assert {r['seed'] for r in q} in ({0},set(SEEDS))
            scene.append(dict(scene=s,arm=a,seeds=len(q),views=q[0]['views'],**{f:mean(r[f] for r in q) for f in FIELDS}))
    for split,names in [('dev',DEV),('training',TRAIN)]:
        for a in modes:
            q=[r for r in scene if r['scene'] in names and r['arm']==a]
            n=sum(r['views'] for r in q)
            assert n==(81 if split=='dev' else 206)
            macro.append(dict(split=split,arm=a,views=n,seeds=q[0]['seeds'],**{f:mean(r[f] for r in q) for f in FIELDS}))
    match=list(pairs(rows,frames,{'selective':['ddd','pool','plain','local','short','noedge','force','open','frequency','snet','smlp','ttt','mmm','go','fusion'],'pool':['ddd']}))
    for name,data in [('tum',rows),('cost',cost),('seals',seals),('paired',match),('scene',scene),('macro',macro)]:
        publish(PUB,name,data)
    print('done',len(seals),len(rows),len(set(t['field'] for t in seals)))
    for q in match:
        if q['split']=='dev' and q['metric']=='ok10_pct':print(q['arm'],q['control'],q['improvement'],q['wins'],q['stable'])
if __name__=='__main__':assess()
