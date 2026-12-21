"""Paired audit of terminal fields and of per-window choices. Counts remain per physical row."""
from pathlib import Path
from statistics import mean
import os,sys,json
import numpy as np
from experiments.v3p_stream import GRID,SCENES,DATA,SEEDS,NOSPLIT,FREEZE,CROSS,key,digest
from experiments.v3p_controls import REF,PUB,read,publish
from experiments.v3p_check import check
from experiments.v3p_board import ARMS,LIMITED
from experiments.v3j_score import collect
from splatgain.v3_learn_data import TRAIN,DEV

EXTRA='--all' in sys.argv
VARIABLE='--variable' in sys.argv
MAPPING={}
FULL=list(ARMS)
JOBS=list(GRID)
if EXTRA:
    from experiments.v3p_refit import XGRID,NAMES
    JOBS+=XGRID
    FULL+=NAMES
if VARIABLE:
    from experiments import v3p_flex as flex
    assert EXTRA
    FULL+=list(flex.NAMES)
    JOBS+=flex.JOBS
    MAPPING=flex.PARENTS
COR=Path(os.environ['COR'])
METRICS=('points','mae_cm','capped_cm','ok10_pct','edge10_pct','miss_pct','psnr','ssim','lpips')
COUNTS=('writes','rolled','retained','initial_old','initial_new','old','new','old_rolled','new_rolled',
        'source_undo','old_moved','children_moved','shifted','positive_rolled','negative_kept','tail')


def weights():
    bank={}
    for p in (['models','refit_models'] if EXTRA else ['models']):
        for r in read(PUB/(p+'.csv')):
            d=DATA/f"fit/{r['arm']}_{r['seed']}"
            assert digest(d/'model.pt')==r['model'] and digest(d/'steps.csv')==r['trace']
            bank[r['arm'],int(r['seed'])]=r['model']
    bank['direct',0]=''
    return bank


def pairs(rows):
    comparisons={'coupled':['mlp','direct','surface','synchronized','go','plain','freeze','old','blind','static','short','local','noexchange','motion'],
        'freeze':['directfix','mlpfix','surface'],'old':['directold','mlpold'],
        'shared':['sharedmlp','motion','direct','coupled'],'motion':['plain','direct'],
        'direct':['directfix','directold','surface'],'mlp':['mlpfix','mlpold']}
    if EXTRA:comparisons.update(revisit=['revisitmlp','direct','coupled','mlp','surface'],revisitmlp=['mlp','direct'])
    if VARIABLE:
        comparisons.update(adaptive=['coupled','flexmlp','flexdirect','freebirth','guard','direct','mlp','surface','go','old'],
               freebirth=['coupled'],guard=['coupled','freeze'],flexdirect=['direct'],flexmlp=['mlp'])
    lookup={(x['scene'],x['arm'],x['seed']):x for x in rows}
    assert len(lookup)==len(rows)
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for a,controls in comparisons.items():
            for b in controls:
                da=(scenes[0],a,0) in lookup
                db=(scenes[0],b,0) in lookup
                seeds=[0] if da and db else SEEDS
                def outcome(name,zero,k):
                    field=np.array([[lookup[s,name,0 if zero else seed][k] for seed in seeds] for s in scenes])
                    if k.startswith('harm_') or k.startswith('fix_'):
                        field=field.astype(float)
                    return field
                for k in (*METRICS[1:],'fix_pp','harm_pp'):
                    d=(outcome(a,da,k)-outcome(b,db,k))*(1 if k in ('fix_pp','ok10_pct','edge10_pct','psnr','ssim') else -1)
                    avg=d.mean(1)
                    leave=[np.delete(avg,i).mean() for i in range(len(avg))]
                    yield dict(split=split,arm=a,control=b,metric=k,improvement=float(d.mean()),wins=int((d>0).sum()),
                          cells=d.size,scene_wins=int((avg>0).sum()),seeds_won=int((d.mean(0)>0).sum()),seeds=len(seeds),
                          loo_min=min(leave),loo_max=max(leave),no_room=np.delete(avg,scenes.index('1_room')).mean() if split=='dev' else '',
                          stable=int(d.mean()>0 and (avg>0).sum()>len(avg)/2 and (d.mean(0)>0).sum()>len(seeds)/2 and min(leave)>0))


def tum():
    bank=weights()
    rows=[];checks=[];pixels=[];counts=[]
    for s in SCENES:
        base=None
        history=None
        folders={(a,k):DATA/f'scores/{s}/{a}_{k}' for a,k in REF+JOBS}
        pop=np.array([int(i).bit_count() for i in range(256)],dtype='u1')
        def masks(a,k):return np.fromfile(folders[a,k]/'correct.bin',dtype='u1')
        bits={(a,k):masks(a,k) for a,k in REF+[('motion',0)]}
        baselines={q:read(folders[q]/'summary.csv')[0] for q in bits}
        for a,k in REF+JOBS:
            z=folders[a,k]
            rec,=read(z/'summary.csv')
            per=read(z/'per_view.csv')
            assert rec['scene']==s and rec['arm']==a and int(rec['seed'])==k
            stamp=[rec[t] for t in ('queries','track','writes','gsplat','planned','missing','valid','views')]+[(q['index'],q['valid']) for q in per]
            if base is None:base=stamp
            assert base==stamp and len(per)+int(rec['missing'])==int(rec['planned'])
            totals={t:'' for t in COUNTS+('windows','child_reobserved','mean_mm','tail_writes','mature','unique_source')}
            if (a,k) not in REF:
                d=DATA/f'maps/{s}/{a}_{k}'
                seal,ev,seen=check(d,a)
                assert seal['output_sha']==rec['map_sha'] and seal['track_sha']==rec['track']
                assert seal['model']==bank[MAPPING.get(a,key(a) if a not in ('revisit','revisitmlp') else a),k]
                if a!='motion':
                    times=[(t['index'],t['writes'],t['rolled'],t['retained']) for t in ev]
                    if history is None:history=times
                    assert times==history
                if a in CROSS or a=='motion':
                    assert seal['poses']==digest(DATA/f'maps/{s}/direct_0/motion.npz')
                if a in FREEZE:assert not any(int(v['shifted']) for v in ev)
                totals.update({name:sum(int(q[name]) for q in ev) for name in COUNTS})
                totals.update(windows=len(ev),child_reobserved=seen,mean_mm=mean(float(q['shift_mm']) for q in ev[:-1]),
                       tail_writes=int(ev[-1]['writes']),mature=sum(int(q['retained']) for q in ev[:-1]),
                       unique_source=len({v.get('source','') for v in ev}) if a!='motion' else 0)
                checks.append(dict(scene=s,arm=a,seed=k,field=seal['output_sha'],model=seal['model'],log=seal['events'],
                        lineage=seal['lineage'],poses=seal['poses'],queries=rec['queries'],score=digest(z/'per_view.csv')))
            mask=masks(a,k)
            valid=int(rec['valid'])
            ok=int(pop[mask].sum())
            assert sum(int(v['ok10']) for v in per)==ok
            def compare(b,j):
                v=bits[b,j]
                u=int(pop[mask&~v].sum())
                loss=int(pop[v&~mask].sum())
                delta=100*(u-loss)/valid
                assert abs(float(rec['ok10_pct'])-float(baselines[b,j]['ok10_pct'])-delta)<1.e-8
                pixels.append(dict(scene=s,arm=a,seed=k,control=b,control_seed=j,valid=valid,
                            repaired=u,damaged=loss,fix_pp=100*u/valid,harm_pp=100*loss/valid,net_pp=delta))
                return (100*u/valid,100*loss/valid)
            fix,harm=compare('plain',0)
            for j in SEEDS if k==0 else [k]:compare('surface',j)
            if a in (*CROSS,'direct'):compare('motion',0)
            rows.append(dict(scene=s,arm=a,seed=k,views=int(rec['views']),planned=int(rec['planned']),
                       sensors=int(rec['writes']),missing=int(rec['missing']),**{name:float(rec[name]) for name in METRICS},
                       fix_pp=fix,harm_pp=harm,**totals,sha=rec['map_sha']))
        strict=[v for v in rows if v['scene']==s and v['writes'] not in (0,'')]
        assert len(strict)==len(JOBS)-1
        assert all(len({v[name] for v in strict})==1 for name in ('windows','writes','rolled','retained','mature','tail_writes'))
        counts.append(dict(scene=s,methods=len(folders),strict=len(strict),**{name:strict[0][name] for name in
                      ('windows','writes','rolled','retained','mature','tail_writes','planned','views')}))
        print('readout',s,len(folders),flush=True)
    assert len(rows)==len(SCENES)*(len(REF)+len(JOBS)) and len(checks)==7*len(JOBS)
    names=list(dict.fromkeys(v['arm'] for v in rows))
    byscene=[];macro=[]
    keys=METRICS+('fix_pp','harm_pp')
    for s in SCENES:
        for a in names:
            q=[v for v in rows if v['arm']==a and v['scene']==s]
            assert {v['seed'] for v in q} in ({0},set(SEEDS))
            byscene.append(dict(scene=s,arm=a,views=q[0]['views'],planned=q[0]['planned'],seeds=len(q),
                                 **{t:mean(v[t] for v in q) for t in keys}))
    for split,scenes in [('dev',DEV),('training',TRAIN)]:
        for a in names:
            part=[q for q in byscene if q['arm']==a and q['scene'] in scenes]
            raw=[v for v in rows if v['arm']==a and v['scene'] in scenes]
            assert len(part)==len(scenes)
            n=part[0]['seeds']
            macro.append(dict(split=split,arm=a,seeds=n,views=sum(v['views'] for v in part),
                   **{t:mean(v[t] for v in part) for t in keys},
                   **{t:sum(v[t] for v in raw)/n if raw[0][t]!='' else '' for t in COUNTS+('mature','child_reobserved',)}))
    pair=list(pairs(rows))
    for filename,values in [('tum',rows),('seals',checks),('accounting',counts),('pixels',pixels),('by_scene',byscene),
                            ('macro',macro),('paired',pair)]:
        publish(PUB,filename,values)
    print('results',len(rows),'new',len(checks),'views',sum(v['views'] for v in rows))
    for v in macro:
        if v['split']=='dev':print(v['arm'],*[round(v[t],6) for t in ('ok10_pct','mae_cm','psnr','fix_pp','harm_pp')])

def corridor():
    bank=weights()
    acts=[]
    for n in (1,2,3):
        d=COR/f'maps/{n}'
        decisions=read(d/'decisions.csv')+(read(d/'revisit_decisions.csv') if EXTRA else [])
        if VARIABLE:decisions+=read(d/'variable_decisions.csv')
        assert [r['arm'] for r in decisions]==FULL
        for r in decisions:
            a=r['arm']
            w=MAPPING.get(a,key(a) if a not in ('revisit','revisitmlp') else a)
            assert r['model']==bank[w,0 if w=='direct' else 11]
            assert r['sites']==decisions[0]['sites']
            with np.load(d/f'maps/{a}/edit.npz') as f:
                x,y=f['actions'],f['kept']
                assert len(x)==int(r['blocks'])
                assert ((y<0)|(y==x)).all()
                for v,c,t in [(x,64,8),(y,48,6)]:
                    splits=(v>=4).sum(1)
                    if VARIABLE and a in flex.FLEX:
                        assert (splits%2==0).all() and (splits<=(20 if c==64 else 16)).all()
                    else:assert np.all(splits==(0 if a in NOSPLIT else t))
                    assert np.all((v>=0).sum(1)*2+splits==c)
                assert int((f['parents']>=0).sum())==int(r['new']) and (f['undo']>=0).sum()==int(r['source_undo'])
                if a in FREEZE:assert not np.any(f['pose'])
                if a in CROSS:
                    with np.load(d/'maps/direct/edit.npz') as base:
                        assert np.array_equal(f['pose'],base['pose']) and np.array_equal(f['stage'],base['stage'])
            assert int(r['writes'])==64*len(x) and int(r['retained'])==48*len(x)
            acts.append(r)
    total=collect(COR/'maps',['surface','synchronized','go',*FULL],control='surface')
    limited=collect(COR/'limit',['limit_'+s for s in LIMITED],control='limit_coupled')
    impact=[]
    for n in [1,2,3]:
        ref=COR/f'maps/{n}/vis/surface'
        original=json.loads((ref/'rendered.json').read_text())
        truth=read(ref/'scores.csv')
        sites=None
        for a in FULL+['limit_'+q for q in LIMITED]:
            root=COR/('limit' if a.startswith('limit_') else 'maps')/str(n)
            out=root/f'vis/{a}'
            m=json.loads((out/'rendered.json').read_text())
            assert all(m[k]==original[k] for k in ['queries','inputs','track','K','views','gsplat','missing'])
            assert digest(root/f'maps/{a}/field.npz')==m['model']
            if a.startswith('limit_'):
                receipt=json.loads((root/f'maps/{a}/done.json').read_text())
                guard=tuple(receipt[t] for t in ('sites','ids','points','extra_points'))
                if sites is None:sites=guard
                assert guard==sites and receipt['points']+receipt['extra_points']<=1250000
            q=read(out/'scores.csv')
            for u,v in zip(q,truth,strict=True):
                assert u['index']==v['index'] and u['valid']==v['valid']
                assert int(u['ok10'])-int(v['ok10'])==int(u['recovered'])-int(u['damaged'])
            def add(k):return sum(int(r[k]) for r in q)
            impact.append(dict(fold=n,arm=a,valid=add('valid'),recovered=add('recovered'),damaged=add('damaged'),
                       net=add('recovered')-add('damaged'),changed=add('changed'),map_sha=m['model']))
    publish(PUB,'corridor',total+limited)
    publish(PUB,'decisions',acts)
    publish(PUB,'impact',impact)
    for r in total+limited:
        if r['fold']==0:print(r['arm'],*[round(r[t],6) for t in ('ok10_pct','mae_cm','psnr','lpips')])


if __name__=='__main__':dict(tum=tum,corridor=corridor)[sys.argv[1]]()
