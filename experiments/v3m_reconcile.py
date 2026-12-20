"""Reconcile final clocks, masks and all stage totals. Share only identical terminal maps."""
from pathlib import Path
from collections import defaultdict
import os
from experiments.v3h_stream_report import read
from experiments.v3h_render import digest


def check():
    root=Path(os.environ['DATA'])
    result=Path('results/v3m')
    if root.resolve()!=root or root.parent.name!='SplatGain-v3m':raise ValueError('wrong workspace')
    cache=defaultdict(list)
    rows=read(result/'tum.csv')
    assert len(rows)==385
    for s in {r['scene'] for r in rows}:
        group=[r for r in rows if r['scene']==s]
        assert len(group)==55 and len({(r['queries'],r['views'],r['writes']) for r in group})==1
        pairs={(r['arm'],int(r['seed'])):r for r in group}
        assert pairs['direct',0]['sha']==pairs['directfixed',0]['sha']
        for row in group:
            name=row['arm']+'_'+row['seed']
            if row['arm'] in ('source_rule','go','trace'):continue
            p=root/'maps'/s/name
            assert (p/'done.json').exists() and read(p/'sealed.csv')[0]['output_sha']==row['sha']
            assert digest(root/'scores'/s/name/'per_view.csv')==row['per_view']
            cache[(s,row['sha'])].append(p/'map.npz')
    assert sum(map(len,cache.values()))==350
    assert len(read(result/'edits.csv'))==42 and len(read(result/'models.csv'))==18
    assert len(read(result/'impact.csv'))==54 and len(read(result/'identify.csv'))==36
    for r in read(result/'macro.csv'):
        if r['arm'] not in ('trace','go','source_rule'):
            assert abs(float(r['rolled'])+float(r['retained'])-float(r['executed']))<1.e-7
    count=size=0
    for group in cache.values():
        if len(group)<2:continue
        reference=group[0]
        assert reference.resolve()==reference and reference.is_relative_to(root/'maps')
        sha=digest(reference)
        for f in group[1:]:
            if reference.samefile(f):continue
            if f.resolve()!=f or f.stat().st_nlink!=1 or not f.is_relative_to(root/'maps'):
                raise ValueError('unexpected target')
            if digest(f)!=sha:continue
            tmp=f.with_name('share.new')
            os.link(reference,tmp)
            if not tmp.samefile(reference):raise ValueError('changed input')
            tmp.replace(f)
            assert f.samefile(reference)
            count+=1
            size+=f.stat().st_size
    print('complete',len(rows),'new',350,'distinct states',len(cache),'shared',count,'bytes',size)


if __name__=='__main__':check()
