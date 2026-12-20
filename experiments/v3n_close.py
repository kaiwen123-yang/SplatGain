"""Final accounting across datasets and cleanup of exact duplicate sealed states only."""
from collections import defaultdict
from pathlib import Path
import os,json
import numpy as np
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3n_stream import SCENES,GRID,EXTRA,REVISIT
from experiments.v3n_board import ARMS
from experiments.v3n_stream import SECOND

OUT=Path('results/v3n')
ROOT=Path(os.environ['BASE'])
DATA=Path(os.environ['DATA'])
COR=Path(os.environ['COR'])


def check():
    if ROOT.resolve()!=ROOT or not ROOT.name.endswith('v3n') or DATA!=ROOT/'run':raise ValueError('wrong workspace')
    states=defaultdict(list)
    rows=read(OUT/'tum.csv')
    assert len(rows)==434 and len(GRID+EXTRA+REVISIT)*7==406
    stats=[]
    for s in SCENES:
        selected=[r for r in rows if r['scene']==s]
        assert len(selected)==62 and len({q['queries'] for q in selected})==1
        assert len({q['sensors'] for q in selected})==1
        strict=[q for q in selected if q['arm'] not in ('go','dual') and not q['arm'].endswith(('free','noroll'))]
        assert len({(t['writes'],t['rollback'],t['retained'],t['tail']) for t in strict})==1
        assert int(strict[0]['writes'])==64*int(strict[0]['windows'])
        assert int(strict[0]['rollback'])==16*(int(strict[0]['windows'])-1)
        for r in selected:
            key=r['arm']+'_'+r['seed']
            assert digest(DATA/'scores'/s/key/'per_view.csv')==r['table']
            if r['arm'] not in ('go','dual'):
                p=DATA/'maps'/s/key
                meta=json.loads((p/'done.json').read_text())
                if r['model']!=meta['output_sha']:raise ValueError('source mismatch')
                states[(s,r['model'])].append(p/'map.npz')
        stats.append(dict(scene=s,methods=len(selected),strict=len(strict),windows=strict[0]['windows'],
                      writes=strict[0]['writes'],rolled=strict[0]['rollback'],retained=strict[0]['retained'],
                      tail=strict[0]['tail'],views=strict[0]['views'],planned=strict[0]['planned']))
    assert sum(map(len,states.values()))==406
    assert len(read(OUT/'corridor.csv'))==112
    assert len(read(OUT/'impact.csv'))==78
    assert len(read(OUT/'models.csv'))+len(read(OUT/'review_models.csv'))==24
    assert len(read(OUT/'matched.csv'))==56
    assert len(read(OUT/'edits.csv'))+len(read(OUT/'edits_review.csv'))==66
    for n in (1,2,3):
        d=COR/f'maps/{n}/maps'
        for a in ['fusion','fusionmlp']:
            with np.load(d/a/'edit.npz') as x,np.load(d/(a+'base')/'edit.npz') as y:
                assert np.array_equal(x['planned'],y['planned'])
                assert np.all((x['kept']>=0).sum(1)==24)
                assert np.all((y['kept']>=0).sum(1)==24)
    for tag in ['first','second']:
        for v in read(OUT/f'storage_{tag}.csv'):
            area='limit' if v['arm'].startswith('limit_') else 'maps'
            meta=json.loads((COR/area/v['fold']/'vis'/v['arm']/'rendered.json').read_text())
            assert meta['model']==v['sha']
    print('verified',len(rows),'distinct new states',len(states),'scored',sum(int(r['views']) for r in rows),flush=True)
    publish(OUT,'accounting',stats)
    merged=size=0
    for group in states.values():
        if len(group)<2:continue
        base=group[0]
        assert base.resolve()==base and base.is_relative_to(DATA/'maps')
        expected=digest(base)
        for p in group[1:]:
            if p.samefile(base):continue
            if p.resolve()!=p or not p.is_relative_to(DATA/'maps') or p.stat().st_nlink!=1:raise ValueError('link')
            if digest(p)!=expected:continue
            swap=p.with_name('identical.link')
            os.link(base,swap)
            if not swap.samefile(base):raise ValueError('verification')
            swap.replace(p)
            if not p.samefile(base):raise ValueError('failed')
            merged+=1
            size+=p.stat().st_size
    print('shared',merged,size,flush=True)


if __name__=='__main__':check()
