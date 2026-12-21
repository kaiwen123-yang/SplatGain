"""Final checks on the signed-off sequence clocks, row counters, weak controls and public evidence."""
import os,sys,json,csv
from pathlib import Path
from collections import defaultdict
from experiments.v3q_protocol import DATA,SCENES,PUB,read,publish,digest
from experiments.v3j_protocol import queries

COR=Path(os.environ['COR'])


def records(name,expected):
    rows=read(PUB/(name+'.csv'))
    assert len(rows)==expected,(name,len(rows),expected)
    return rows


def close():
    for path in PUB.glob('*.csv'):
        with path.open() as fh:
            r=csv.reader(fh)
            names=next(r)
            assert len(names)==len(set(names))
            assert all(len(row)==len(names) and not any(t.lower() in ('-inf','nan','inf') for t in row) for row in r),path
    scores=records('tum',427)
    costs=records('cost',371)
    auth={(v['scene'],v['arm'],v['seed']):v for v in records('seals',371)}
    old=records('references',65)
    controls=records('corridor',112)
    fields=records('storage',66)
    models=records('models',18)
    assert sum(int(v['steps']) for v in models)==15552
    for name,k in [('prefixes',344),('counterfactual',1720),('interaction',344),('loop',12),
             ('direction',1008),('channels',336),('first_pass',42),('decisions',63),('impact',66),
             ('localization',3),('relocalized',84),('matched',196)]:records(name,k)
    results=[]
    for s in SCENES:
        subset=[q for q in scores if q['scene']==s]
        assert len(subset)==61 and len({q['views'] for q in subset})==1
        c=[v for v in costs if v['scene']==s]
        assert len(c)==53
        strict=[v for v in c if v['protocol']=='strict']
        assert len(strict)==39
        for k in ['writes','retained','windows','rolled','mature','tail_writes']:
            assert len({v[k] for v in strict})==1
        hashes=set()
        for v in c:
            a,k=v['arm'],v['seed']
            d=DATA/f'maps/{s}/{a}_{k}'
            z=DATA/f'scores/{s}/{a}_{k}'
            row=auth[s,a,k]
            m=json.loads((d/'done.json').read_text())
            assert digest(d/'events.csv')==row['events']==m['log']
            assert digest(d/'edit.npz')==row['edit']==m['edit']
            assert digest(z/'per_view.csv')==row['score']
            assert m['output_sha']==row['map_sha']
            hashes.add(row['map_sha'])
        results.append(dict(scene=s,controls=8,new=53,distinct=len(hashes),configurations=61,
                   planned=int(subset[0]['planned']),scored=int(subset[0]['views']),included_failures=0))
    for n in ('1','2','3'):
        base=[r for r in controls if r['fold']==n]
        fresh=[x for x in fields if x['fold']==n]
        assert len(base)==25 and len(fresh)==22
        for x in fresh:
            a=x['arm']
            z=COR/('limit' if a.startswith('limit_') else 'maps')/n/'vis'/a
            assert json.loads((z/'rendered.json').read_text())['model']==x['sha']
        assert all(int(r['views'])==len(queries(int(n))) for r in base)
        results.append(dict(scene='lap'+n,controls=3,new=22,distinct=len({x['sha'] for x in fresh}),configurations=25,
                        planned=len(queries(int(n))),scored=int(base[0]['views']),included_failures=int(base[0]['missing'])))
    assert sum(r['included_failures'] for r in results)==6
    publish(PUB,'receipt',results)
    print('tum views',sum(r['scored']*r['configurations'] for r in results[:7]))
    print('map views',sum(r['scored']*r['configurations'] for r in results[7:]))
    print('shared',sum(int(r['shared']) for r in fields))
    print('complete',flush=True)


if __name__=='__main__':close()
