"""Check paired write/read clocks, model identities, calibrated metrics and transaction counts."""
from pathlib import Path
import sys,os,json
from statistics import mean
from hashlib import sha256
import numpy as np
from experiments.v3n_stream import GRID,SEEDS,SCENES,backbone,SECOND,REVISIT
from experiments.v3n_coupled import EXTRA,VARIANTS
from experiments.v3n_board import ARMS,LIMITED
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3j_score import collect
from splatgain.v3_learn_data import TRAIN,DEV

OUT=Path('results/v3n')
FINAL='--all' in sys.argv
DATA=Path(os.environ['DATA'])
COR=Path(os.environ['COR'])
CONTROLS=[('dual',k) for k in SEEDS]+[('go',0)]
METRICS=['points','mae_cm','capped_cm','ok10_pct','edge10_pct','miss_pct','psnr','ssim','lpips']
COUNTS=['writes','reviews','rollback','retained','removed','shared_fit','tail','replayed','different','births_apart',
        'unsupported','positive_dropped','harmful_dropped','harmful_kept']
PROFILE=['shift_mm','turn_deg','plane_mm','pose_response_mm','reranked','moved']


def weights():
    bank={(r['arm'],int(r['seed'])):r['model'] for r in read(OUT/'models.csv')}
    bank.update({('previous',int(r['seed'])):r['model'] for r in read(Path('results/v3m/models.csv')) if r['arm']=='dual'})
    if FINAL:bank.update({(r['arm'],int(r['seed'])):r['model'] for r in read(OUT/'review_models.csv')})
    bank['analytic',0]=''
    return bank


def tum():
    models=weights()
    rows=[]
    for s in SCENES:
        identity=None
        budget=None
        for a,k in CONTROLS+GRID+EXTRA+(REVISIT if FINAL else []):
            z=DATA/f'scores/{s}/{a}_{k}'
            row,=read(z/'summary.csv')
            plots=read(z/'per_view.csv')
            camera=[(q['index'],q['valid']) for q in plots]+[row[t] for t in ['queries','track','planned','views','missing','valid','writes','gsplat']]
            if identity is None:identity=camera
            if (camera!=identity or row['scene']!=s or row['arm']!=a or int(row['seed'])!=k
                    or len(plots)+int(row['missing'])!=int(row['planned'])):raise ValueError('query mismatch')
            stats=dict.fromkeys(COUNTS+PROFILE+['review_changed'],'')
            windows=''
            if (a,k) not in CONTROLS:
                folder=DATA/f'maps/{s}/{a}_{k}'
                cfg,=read(folder/'sealed.csv')
                if cfg['model']!=models[backbone(a),k] or cfg['output_sha']!=row['map_sha']:
                    raise ValueError(('changed policy or readout',s,a,k))
                actions=read(folder/'events.csv')
                windows=len(actions)
                assert len(actions)==int(row['writes'])//2
                for j,v in enumerate(actions):
                    assert int(v['pairs'])>=32 and int(v['writes'])==64
                    assert int(v['retained'])+int(v['rollback'])==64 and int(v['retained'])%2==0
                    assert int(v['tail'])==(64 if j+1==windows else 0)
                    if not a.endswith(('free','noroll')):assert int(v['rollback'])==(0 if j+1==windows else 16)
                stats.update({q:sum(int(v[q]) for v in actions) for q in COUNTS})
                if a in SECOND:stats['review_changed']=sum(int(v['review_changed']) for v in actions)
                if a in VARIANTS or a in SECOND:
                    stats.update({q:mean(float(v[q]) for v in actions if not int(v['tail'])) for q in PROFILE})
                if not a.endswith(('free','noroll')):
                    sign=[(v['index'],v['writes'],v['rollback'],v['retained']) for v in actions]
                    if budget is None:budget=sign
                    assert sign==budget
            rows.append(dict(scene=s,arm=a,seed=k,planned=row['planned'],views=row['views'],missing=row['missing'],
                             sensors=row['writes'],windows=windows,**{q:row[q] for q in METRICS},**stats,
                             model=row['map_sha'],queries=row['queries'],table=digest(z/'per_view.csv')))
    groups=list(dict.fromkeys(r['arm'] for r in rows))
    means=[]
    macro=[]
    for s in SCENES:
        for name in groups:
            r=[q for q in rows if q['scene']==s and q['arm']==name]
            assert {x['seed'] for x in r} in ({0},set(SEEDS))
            means.append(dict(scene=s,arm=name,seeds=len(r),planned=r[0]['planned'],views=r[0]['views'],
                          **{k:mean(float(q[k]) for q in r) for k in METRICS}))
    comparisons=[]
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for name in groups:
            r=[q for q in means if q['scene'] in scenes and q['arm']==name]
            b=[q for q in rows if q['scene'] in scenes and q['arm']==name]
            number=r[0]['seeds']
            macro.append(dict(split=split,arm=name,seeds=number,views=sum(int(q['views']) for q in r),
                      **{k:mean(q[k] for q in r) for k in METRICS},
                      **{k:sum(q[k] for q in b)/number if b[0][k]!='' else '' for k in COUNTS},
                      **{k:mean(q[k] for q in b) if b[0][k]!='' else '' for k in PROFILE}))
        def matrix(a,k):
            lookup={(q['scene'],q['seed']):float(q[k]) for q in rows if q['arm']==a and q['scene'] in scenes}
            return np.array([[lookup[s,i if (s,i) in lookup else 0] for i in SEEDS] for s in scenes])
        for a,controls in [('joint',['analytic','mlp','previous','dual','go','additive','nointeraction','short',
                                       'shuffled','free','noroll']),('coupled',['joint','planeonly','poseonly','coupledopt','coupledmlp']),
                            ('free',['mlpfree','analyticfree']),('analytic',['analyticnoroll','analyticfree'])]+([('fusion',['fusionmlp','fusionbase','coupledopt','coupled','joint','dual']),
                            ('fusionmlp',['fusionmlpbase','coupledmlp'])] if FINAL else []):
            for b in controls:
                for col in METRICS[1:]:
                    diff=(matrix(a,col)-matrix(b,col))*(1. if col in ('ok10_pct','edge10_pct','psnr','ssim') else -1.)
                    d=diff.mean(1)
                    comparisons.append(dict(split=split,arm=a,control=b,metric=col,improvement=diff.mean(),
                        wins=int((diff>0).sum()),cells=diff.size,scenes_won=int((d>0).sum()),
                        seeds_won=int((diff.mean(0)>0).sum()),loo_min=min(np.delete(d,i).mean() for i in range(len(d)))))
    for name,r in [('tum',rows),('by_scene',means),('macro',macro),('paired',comparisons)]:publish(OUT,name,r)
    print('maps',len(rows),len(GRID),len(EXTRA),sum(int(r['views']) for r in rows))
    print({q:sum(r[q] for r in rows if r[q]!='') for q in COUNTS})
    for q in macro:
        if q['split']=='dev':print(q['arm'],*[round(q[k],6) for k in ('mae_cm','ok10_pct','miss_pct','psnr')])


def decisions():
    bank=weights()
    rows=[]
    for n in (1,2,3):
        d=COR/f'maps/{n}'
        with np.load(d/'pairs.npz') as f:ids,src=f['ids'],f['sources']
        tag=sha256(ids.astype('<i8').tobytes()+src.astype('<i8').tobytes()).hexdigest()
        assert all(len(np.unique(row))==204 for row in ids)
        meta=read(d/('revisit.csv' if FINAL else 'transactions.csv'))
        assert sorted(r['arm'] for r in meta)==sorted(SECOND if FINAL else ARMS)
        for row in meta:
            a=row['arm']
            key=backbone(a)
            assert row['model']==bank[key,0 if key=='analytic' else 11] and row['pairs']==tag
            with np.load(d/'maps'/a/'edit.npz') as record:
                start,kept,removed=record['planned'],record['kept'],record['removed']
                assert ((start>=0).sum(1)==32).all()
                assert (src[start>=0,0]!=src[start>=0,1]).all() and (src[start>=0,0]>=0).all()
                assert ((kept<0)|(kept==start)).all() and int((kept>=0).sum()*2)==int(row['retained'])
                if not a.endswith(('free','noroll')):assert ((kept>=0).sum(1)==24).all()
                assert (removed>=0).sum()==int(row['removed'])
            rows.append(row)
    publish(OUT,'edits_review' if FINAL else 'edits',rows)
    for a in (SECOND if FINAL else ARMS):
        subset=[v for v in rows if v['arm']==a]
        print(a,*[sum(int(r[k]) for r in subset) for k in ('writes','rolled','retained','removed','shared_fit')])


def corridor():
    arms=list(ARMS)+(list(SECOND) if FINAL else [])
    full=collect(COR/'maps',['dual','go',*arms],control='dual')
    low=collect(COR/'limit',['limit_'+s for s in LIMITED],control='limit_joint')
    totals=[]
    for n in (1,2,3):
        prev=COR/f'maps/{n}/vis/dual'
        ref=json.loads((prev/'rendered.json').read_text())
        common=sum(int(r['ok10']) for r in read(prev/'scores.csv'))
        ceiling=None
        for name in arms+['limit_'+a for a in LIMITED]:
            folder=COR/('limit' if name.startswith('limit_') else 'maps')/str(n)
            target=folder/'vis'/name
            meta=json.loads((target/'rendered.json').read_text())
            assert all(meta[k]==ref[k] for k in ['inputs','track','views','K','gsplat','missing'])
            if name.startswith('limit_'):
                info=json.loads((folder/'maps'/name/'done.json').read_text())
                state=[info[k] for k in ('ids','pairs','points','extra_points')]
                if ceiling is None:ceiling=state
                assert state==ceiling and info['points']+info['extra_points']<=1250000
            r=read(target/'scores.csv')
            data={q:sum(int(t[q]) for t in r) for q in ['valid','recovered','damaged','changed','ok10']}
            assert data['ok10']-common==data['recovered']-data['damaged']
            totals.append(dict(fold=n,arm=name,**data))
    publish(OUT,'corridor',full+low)
    publish(OUT,'impact',totals)
    for row in full+low:
        if not row['fold']:print(row['arm'],*[round(row[k],6) for k in ('mae_cm','ok10_pct','miss_pct','psnr')])


def pixels():
    rows=sum([read(DATA/f'output/gains_{s}.csv') for s in SCENES],[])
    stats=[]
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for a,ref in sorted({(r['arm'],r['reference']) for r in rows}):
            group=[r for r in rows if r['scene'] in scenes and r['arm']==a and r['reference']==ref]
            assert len(group) in [len(scenes),3*len(scenes)]
            stats.append(dict(split=split,arm=a,reference=ref,**{q:mean(float(t[q]) for t in group)
                                for q in ('positive_pp','negative_pp','net_pp')}))
    publish(OUT,'pixels',rows)
    publish(OUT,'mean_pixels',stats)
    for r in stats:
        if r['split']=='dev':print(r)


if __name__=='__main__':
    dict(tum=tum,decisions=decisions,corridor=corridor,pixels=pixels)[sys.argv[1]]()
