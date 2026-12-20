"""Final validation against model, field, event and pixel-level receipts."""
import os,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from experiments.v3h_render import digest
from experiments.v3h_stream_report import read,publish
from experiments.v3o_stream import SCENES
from experiments.v3o_board import ARMS
from experiments.v3o_extension import NAMES
from splatgain.seedmap import SeedMap

BASE=Path(os.environ['BASE'])
DATA=Path(os.environ['DATA'])
COR=Path(os.environ['COR'])
PUB=Path('results/v3o')


def main():
    assert BASE.resolve()==BASE and BASE.name.endswith('v3o') and DATA==BASE/'run'
    results=read(PUB/'tum.csv')
    seals=read(PUB/'seals.csv')
    assert len(results)==434 and len(seals)==385
    checks={(r['scene'],r['arm'],r['seed']):r for r in seals}
    assert len(checks)==len(seals)
    allmaps=defaultdict(list)
    accounting=[]
    for s in SCENES:
        q=[v for v in results if v['scene']==s]
        assert len(q)==62 and len({v['queries'] for v in q})==1
        samples=[r for r in q if r['writes']!='']
        strict=[r for r in samples if not r['arm'].endswith('wait')]
        assert len(samples)==55 and len(strict)==48
        for key in ['writes','rolled','retained','tail_writes']:
            assert len({r[key] for r in strict})==1
        assert len({r['mature_retained'] for r in samples})==1
        for r in samples:
            a=r['arm'];k=r['seed']
            ck=checks[s,a,k]
            model=DATA/f'maps/{s}/{a}_{k}'
            score=DATA/f'scores/{s}/{a}_{k}'
            f=json.loads((model/'done.json').read_text())
            assert f['output_sha']==r['sha']==ck['field']==SeedMap.load(model/'map.npz').fingerprint
            assert digest(model/'events.csv')==ck['log'] and digest(score/'per_view.csv')==ck['score']
            allmaps[s,r['sha']].append(model/'map.npz')
        one=strict[0]
        accounting.append(dict(scene=s,methods=len(q),new=len(samples),strict=len(strict),
             **{k:one[k] for k in ['windows','writes','rolled','retained','mature_retained','tail_writes','planned','views']}))
    for t in ['models','extra_models']:
        for r in read(PUB/f'{t}.csv'):
            z=DATA/'fit'/(r['arm']+'_'+r['seed'])
            assert digest(z/'model.pt')==r['model']
            assert digest(z/'steps.csv')==r['trace']
    assert len(read(PUB/'edits.csv'))==3*(len(ARMS)+len(NAMES))
    assert len(read(PUB/'impact.csv'))==63 and len(read(PUB/'corridor.csv'))==96
    assert len(read(PUB/'matched.csv'))==224 and len(read(PUB/'crossed.csv'))==6
    for key,expected in [('dense_matched',56),('prefix_pairs',196),('factor',21),('trust_validation',672)]:
        assert len(read(PUB/f'{key}.csv'))==expected
    for part in ['first','second']:
        for row in read(PUB/f'storage_{part}.csv'):
            name=row['arm']
            path=COR/('limit' if name.startswith('limit_') else 'maps')/row['fold']/'vis'/name/'rendered.json'
            assert json.loads(path.read_text())['model']==row['sha']
    # Independent check that the net difference agrees with the scored denominator.
    byid={(r['scene'],r['arm'],int(r['seed'])):float(r['ok10_pct']) for r in results}
    for row in read(PUB/'pixels.csv'):
        if row['reference']=='plain':continue
        x=byid[row['scene'],row['arm'],int(row['seed'])]
        y=byid[row['scene'],row['reference'],int(row['base_seed'])]
        assert abs(x-y-float(row['net_pp']))<1.e-8
    publish(PUB,'accounting',accounting)
    print('verified',len(results),'new',len(seals),'distinct',len(allmaps),'views',sum(int(r['views']) for r in results))
    count=shared=0
    for group in allmaps.values():
        if len(group)<2:continue
        original=group[0]
        assert original.resolve()==original and original.is_relative_to(DATA/'maps')
        for p in group[1:]:
            if p.samefile(original):continue
            assert p.resolve()==p and p.is_relative_to(DATA/'maps') and p.stat().st_nlink==1
            if digest(p)!=digest(original):continue
            tmp=p.with_name('identical.link')
            os.link(original,tmp)
            assert tmp.samefile(original)
            tmp.replace(p)
            assert p.samefile(original)
            count+=1
            shared+=p.stat().st_size
    print('shared maps',count,shared)


if __name__=='__main__':main()
