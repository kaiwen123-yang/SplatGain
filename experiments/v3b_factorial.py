"""Three models x three seeds x four development sequences, fed back to tracking."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean,stdev

from experiments.v3b_report import read,save
from experiments.v3b_summary import METRICS,SCENES

METHODS=('geo','plain','mlp')
SEEDS=(11,29,47)
MATCHES=tuple(product(SCENES,METHODS,SEEDS))
ADDITIONAL=('ate_cm','first_rmse_cm','rpe_mm','points','loops','actions',
            'feedback_after_edit','review_accepted','review_withdrawn')
CONTRAST=('pose_l1_cm','pose_ok2_pct','pose_miss_pct','pose_penalty_cm',
          'edit_l1_cm','edit_ok2_pp','edit_miss_pp','edit_penalty_cm')


def lookup(path, *, subset=None):
    data={}
    for row in read(path):
        if subset and not subset(row):
            continue
        key=row['scene'],row['arm']
        if key in data:
            raise ValueError('duplicate '+str(key))
        data[key]=row
    return data


def check_config(row,model):
    config=dict(model=model,front='full',anchors='fixed',feedback='1',sync='1',
                paced='0',guard='0',guard_delay='0',delay='1',window='16',
                graph='1',compact='1',stride='1',active_keys='0')
    if any(row[k]!=v for k,v in config.items()):
        raise ValueError('mismatched experiment '+model)


def per_run(root,control,clock,projection):
    runs=lookup(root/'runs.csv')
    scores=lookup(root/'quality.csv',subset=lambda r:r['clock']==clock and r['projection']==projection)
    poses=lookup(root/'motion.csv')
    without=lookup(root/'transplant_summary.csv',subset=lambda r:r['projection']==projection)
    baseline=lookup(control/'runs.csv')
    checks=lookup(root/'transplant_maps.csv')
    expected={(s,f'f_{m}_{k}') for s,m,k in MATCHES}
    if any(set(t)!=expected for t in [runs,scores,poses,without,checks]):
        raise ValueError('unbalanced matrix')
    for scene,method,seed in MATCHES:
        name=f'{method}_{seed}'
        key=scene,'f_'+name
        r,q,p,t=runs[key],scores[key],poses[key],without[key]
        check_config(r,name)
        if checks[key]['original']!=r['sha'] or r['attempts']!=p['attempts']:
            raise ValueError('unverified model')
        if r['scheduled']!=baseline[scene,'seed']['scheduled'] or r['attempts']!=baseline[scene,'seed']['attempts']:
            raise ValueError('changed schedule')
        tag=dict(clock=clock,projection=projection,scene=scene,method=method,seed=seed,
                 baseline_equal=int(r['sha']==baseline[scene,'geo']['sha']) if name=='geo_11' else '',
                 attempts=r['attempts'],failed=r['failed'],integrations=r['integrations'])
        if q['queries']!=q['scored'] or q['rays']!=t['rays'] or t['scored']!=q['scored']:
            raise ValueError('query support changed')
        vals={k:float(q[k]) for k in METRICS}
        vals.update(ate_cm=float(p['ate_rmse_m'])*100,first_rmse_cm=float(p['first_rmse_cm']),
                    rpe_mm=float(p['rpe_translation_rmse_m'])*1000,
                    **{k:int(r[k]) for k in ADDITIONAL[3:]})
        if clock=='final':
            for k,alias,unit in [('hit_l1_cm','l1','cm'),('ok2_pct','ok2','pp'),
                                 ('miss_pct','miss','pp'),('l1_miss1m_cm','penalty','cm')]:
                vals['pose_'+alias+('_pct' if unit=='pp' else '_cm')]=float(t[k])
                vals['edit_'+alias+'_'+unit]=vals[k]-float(t[k])
        yield {**tag,**vals}


def aggregate(rows,clock,projection):
    by={(r['scene'],r['method'],r['seed']):r for r in rows}
    if set(by)!=set(MATCHES) or len(rows)!=len(by):
        raise ValueError('missing or duplicate paired trial')
    for scene in (*SCENES,'macro'):
        scenes=SCENES if scene=='macro' else [scene]
        for method in METHODS:
            part=[by[s,method,k] for s in scenes for k in SEEDS]
            metrics=METRICS+ADDITIONAL+(CONTRAST if clock=='final' else ())
            avg={key:mean(r[key] for r in part) for key in metrics}
            # For macro SD the replicate is the matched seed, not a pixel or a view.
            means=[mean(by[s,method,k]['hit_l1_cm'] for s in scenes) for k in SEEDS]
            wins={}
            if method=='geo':
                for alt in ('plain','mlp'):
                    other=[by[s,alt,k] for s in scenes for k in SEEDS]
                    for key,sign in [('hit_l1_cm',-1),('ok2_pct',1),('l1_miss1m_cm',-1)]:
                        wins['wins_vs_'+alt+'_'+key]=sum(sign*(x[key]-y[key])>0
                                                        for x,y in zip(part,other,strict=True))
            if clock=='final':
                wins.update(edit_lower_l1=sum(r['edit_l1_cm']<0 for r in part),
                            edit_higher_ok2=sum(r['edit_ok2_pp']>0 for r in part),
                            edit_lower_penalty=sum(r['edit_penalty_cm']<0 for r in part))
            yield dict(clock=clock,projection=projection,scene=scene,method=method,n=len(part),
                       **avg,seed_sd_cm=stdev(means),**wins)


def run(a):
    detail,summary=[],[]
    for clock,projection in product(('final','prefix'),('bounded','original')):
        rows=list(per_run(a.source,a.control,clock,projection))
        detail.extend(rows)
        summary.extend(aggregate(rows,clock,projection))
    a.out.mkdir(exist_ok=True,parents=True)
    save(a.out/'factorial.csv',detail)
    save(a.out/'means.csv',summary)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/v3b/system/factorial'))
    p.add_argument('--control',type=Path,default=Path('results/v3b/system/coupled'))
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
