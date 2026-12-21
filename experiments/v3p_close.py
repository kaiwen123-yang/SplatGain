"""Final cross-file checks for the public results, using only D57-local evidence."""
from pathlib import Path
from collections import Counter
import os,csv,json
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3p_protocol import DATA,PUB,SCENES

COR=Path(os.environ['COR'])


def records(key,n):
    rows=read(PUB/f'{key}.csv')
    assert len(rows)==n,(key,len(rows),n)
    return rows


def main():
    for path in PUB.glob('*.csv'):
        with path.open() as h:
            q=csv.reader(h)
            names=next(q)
            assert len(names)==len(set(names))
            for v in q:
                assert len(v)==len(names) and not any(t.lower() in ('inf','-inf','nan') for t in v),path
    for k,n in [('ray_support',344),('prefixes',344),('forks',6912),('matched',224),
          ('references',65),('revisit_traces',18),('precision_probe',336),('child_allocation',15),('seals',434),
          ('mechanism',434),('visibility',6),('direct_check',7)]:records(k,n)
    fit=records('models',18)+records('refit_models',6)
    assert sum(int(v['steps']) for v in fit)==19008
    restored=records('storage',66)
    other=records('storage_other',24)
    paths=set()
    for v in restored+other:
        n,a=v['fold'],v['arm']
        z=COR/('limit' if a.startswith('limit_') else 'maps')/n
        assert v['sha']==json.loads((z/f'vis/{a}/rendered.json').read_text())['model']
        paths.add((n,a))
    assert len(paths)==90
    print('shared',sum(int(v['first'])+int(v['secondary']) for v in restored)+sum(int(v['shared']) for v in other))
    runs=records('tum',490)
    ablation=records('factorial',58)
    checks=records('accounting',7)
    controls=records('corridor',120)
    records('decisions',69)
    records('impact',81)
    summary=[]
    for s in SCENES:
        q=[r for r in runs if r['scene']==s]
        z=[r for r in ablation if r['scene']==s]
        n,=[r for r in checks if r['scene']==s]
        assert len(q)==70 and len(z)==7 and n['strict']=='61'
        assert len({v['views'] for v in q+z})==1
        fields=[v['sha'] for v in q if v['writes']!='']+[v['fixed_old_map'] for v in z]
        assert len(fields)==69
        total=0
        for f in (DATA/f'maps/{s}').glob('*/done.json'):
            r=json.loads(f.read_text())
            assert r['output_sha'] in fields and digest(f.parent/'events.csv')==r['events']
            assert digest(f.parent/'motion.npz')==r['poses'] and digest(f.parent/'lineage.npz')==r['lineage']
            total+=1
        assert total==69 and len(list((DATA/f'scores/{s}').glob('*/correct.bin')))==77
        summary.append(dict(scene=s,new=69,controls=8,variants=77,planned_per_variant=int(n['planned']),
                   scored_per_variant=int(n['views']),failures_included=0,distinct_new=len(set(fields))))
    for n in ('1','2','3'):
        q=[r for r in controls if r['fold']==n]
        z=[r for r in ablation if r['scene']=='lap'+n]
        assert len(q)==30 and len(z)==3 and len({v['views'] for v in q+z})==1
        assert len({v['missing'] for v in q})==1
        summary.append(dict(scene='lap'+n,new=30,controls=3,variants=33,planned_per_variant=int(q[0]['views']),
                scored_per_variant=int(q[0]['views']),failures_included=int(q[0]['missing']),
                distinct_new=len({r['sha'] for r in restored+other if r['fold']==n})))
    assert sum(r['failures_included'] for r in summary)==6
    assert sum(r['scored_per_variant'] for r in summary)==287+1158
    publish(PUB,'receipt',summary)
    print('views',sum(v['variants']*v['scored_per_variant'] for v in summary[:7]),
          sum(v['variants']*v['scored_per_variant'] for v in summary[7:]))
    print('complete',len(fit),len(paths),sum(r['new'] for r in summary[:7]),flush=True)


if __name__=='__main__':main()
