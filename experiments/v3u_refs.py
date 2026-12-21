"""Confirm reference models, views, clocks and paired outcomes without changing old results."""
from pathlib import Path
import os,json
from experiments import v3t_preflight as previous
from experiments.v3t_preflight import read,publish,digest,SCENES
PUB=Path(__file__).resolve().parents[1]/'results/v3u'
T=Path(os.environ['VT'])

def check():
    previous.OUT=PUB
    previous.check()
    rows=read(PUB/'references.csv')
    for s in SCENES:
        exemplar=next(r for r in rows if r['scene']==s)
        for a in ('selective','pool'):
            for k in (11,29,47):
                d=T/f'run/scores/{s}/{a}_{k}'
                p=T/f'run/maps/{s}/{a}_{k}'
                m,=read(d/'summary.csv')
                assert json.loads((p/'done.json').read_text())['output_sha']==m['map_sha']
                assert (p/'map.npz').is_file()
                assert all(m[t]==exemplar[t] for t in ('queries','track','views','valid'))
                assert m['writes']==exemplar['inputs']
                rows.append(dict(scene=s,method='t_'+a,seed=k,queries=m['queries'],track=m['track'],
                    inputs=m['writes'],views=m['views'],valid=m['valid'],map=m['map_sha'],mask=digest(d/'correct.bin')))
    for r in read(PUB.parent/'v3t/models.csv'):
        base=T/'run/fit'/(r['arm']+'_'+r['seed'])
        assert digest(base/'model.pt')==r['model'] and digest(base/'steps.csv')==r['trace']
    for n in '123':
        for a in ('selective','pool','limit_selective','limit_pool'):
            p=T/'boards'/n/a
            score,=read(p/'scores/summary.csv')
            assert digest(p/'field.npz')==score['model']
            info,_=previous.verify(previous.R/'corridor/paths'/n)
            assert score['inputs']==info['inputs'] and score['track']==info['poses']
    assert len(rows)==98
    publish(PUB,'references',rows)
    print('including v3t',len(rows),'conditions')
if __name__=='__main__':check()
