"""Verify the archived map, model, query and action receipts before a v3t run."""
import os, hashlib, csv, json
from pathlib import Path
from experiments.v3h_stream_report import read,publish
from experiments.v3h_render import digest
from experiments.v3j_protocol import verify
from experiments.v3l_external import SCENES
BASE=Path(os.environ['BASE'])
VS=Path(os.environ['VS'])
R=Path(os.environ['VR'])
OUT=Path(__file__).resolve().parents[1]/'results/v3t'

def check():
    rows=[]
    for s in SCENES:
        clock=None
        for a,root,seeds in [('relation',VS,(11,29,47)),('pool',VS,(11,29,47)),('ddd',R,(0,)),('go',R,(0,))]:
            for k in seeds:
                d=root/f'run/scores/{s}/{a}_{k}'
                m,=read(d/'summary.csv')
                key=[m[x] for x in ('track','queries','planned','views','missing','valid','writes','gsplat')]
                if not clock:clock=key
                assert key==clock and m['scene']==s and m['arm']==a
                assert (d/'correct.bin').is_file()
                if a=='go':
                    file=next((VS/'run/external'/s/'goRun/gs/merged').glob('*/point_cloud.ply'))
                    assert digest(file)==m['map_sha']
                else:
                    p=root/f'run/maps/{s}/{a}_{k}'
                    assert json.loads((p/'done.json').read_text())['output_sha']==m['map_sha']
                    assert (p/'map.npz').is_file()
                rows.append(dict(scene=s,method=a,seed=k,queries=m['queries'],track=m['track'],
                         inputs=m['writes'],views=m['views'],valid=m['valid'],map=m['map_sha'],mask=digest(d/'correct.bin')))
    assert len(rows)==56 and sum(int(r['views']) for r in rows)==287*8
    for r in read(OUT.parent/'v3s/models.csv'):
        d=VS/'run/fit'/(r['arm']+'_'+r['seed'])
        assert digest(d/'model.pt')==r['model'] and digest(d/'steps.csv')==r['trace']
    for n in ('1','2','3'):
        c=R/'corridor'
        info,_=verify(c/'paths'/n)
        for a in ('relation','pool','limit_relation','limit_pool'):
            p=VS/'boards'/n/a
            q,=read(p/'scores/summary.csv')
            assert digest(p/'field.npz')==q['model']
            assert q['inputs']==info['inputs'] and q['track']==info['poses']
        assert len(list((c/'maps'/n/'pack').glob('*.npz')))==info['anchors']
        assert digest(c/'maps'/n/'GOFusion.ply')==read(c/'score'/n/'P1/go/X1/summary.csv')[0]['model']
    publish(OUT,'references',rows)
    print('frozen TUM controls',len(rows),'networks',18,'folds',3)
if __name__=='__main__':check()
