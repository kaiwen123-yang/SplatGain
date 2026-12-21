"""Match all fields and query masks against the published v3q controls before rebuilding."""
import os,sys,json
from pathlib import Path
from experiments.v3o_controls import metric,evaluate,read
from experiments.v3j_protocol import queries
from experiments.v3h_render import digest
from experiments.v3h_stream_report import publish
from experiments.v3l_external import SCENES

Q=Path(os.environ['VQ'])
D=Path(os.environ['DATA'])
C=Path(os.environ['COR'])
P=Path(os.environ['PREV'])
PUB=Path(__file__).resolve().parents[1]/'results/v3r'
REF=[('go',0),('plain',0),('direct',0)]+[(a,k) for a in ('joint','mlp') for k in (11,29,47)]


def directory(s,a,k):
    if a=='go':return P/'run/external'/s
    return (P if a=='plain' else Q)/f'run/maps/{s}/{a}_{k}'


def tum(s):
    net=metric()
    for a,k in REF:
        d=D/f'scores/{s}/{a}_{k}'
        d.mkdir(exist_ok=True,parents=True)
        if not (d/'summary.csv').exists():
            evaluate(s,a,k,directory(s,a,k),d,net,save_views=a=='joint' and k==11)
        v,=read(d/'summary.csv')
        source=Q/f'run/scores/{s}/{a}_{k}'
        ref,=read(source/'summary.csv')
        assert all(v[t]==ref[t] for t in ('queries','track','valid','views','writes','map_sha','gsplat'))
        assert all(abs(float(v[t])-float(ref[t]))<1e-6 for t in ('mae_cm','ok10_pct','psnr'))
        if a=='go':
            for row in read(d/'per_view.csv'):
                name=row['index']+'.npz'
                if not (d/name).exists():os.link(source/name,d/name)
        print(s,a,k,'verified',flush=True)


def collect():
    records=[]
    for s in SCENES:
        for a,k in REF:
            v,=read(D/f'scores/{s}/{a}_{k}/summary.csv')
            records.append({t:v[t] for t in ('scene','arm','seed','map_sha','queries','track','views','valid','mae_cm','ok10_pct','psnr')})
    for n in (1,2,3):
        for a in ['joint','go','direct','mlp']:
            d=C/f'old/{n}/vis/{a}'
            src=Q/f'corridor/maps/{n}/vis/{a}'
            v,=read(d/'summary.csv')
            ref,=read(src/'summary.csv')
            m,u=[json.loads((x/'rendered.json').read_text()) for x in [d,src]]
            assert all(m[t]==u[t] for t in ('model','views','inputs','track','missing','queries','gsplat','K'))
            assert all(abs(float(v[t])-float(ref[t]))<1.e-6 for t in ('mae_cm','ok10_pct','valid','psnr'))
            records.append(dict(scene=f'lap{n}',arm=a,seed=0 if a in ('go','direct') else 11,map_sha=m['model'],
                queries=m['views'],track=m['track'],**{t:v[t] for t in ('views','valid','mae_cm','ok10_pct','psnr')}))
            if a=='go':
                for i in queries(n):
                    p,r=d/str(i),src/str(i)
                    if not p.samefile(r) and digest(p)==digest(r):
                        tmp=p.with_suffix('.share')
                        os.link(r,tmp)
                        tmp.replace(p)
    assert len(records)==75
    publish(PUB,'references',records)
    print('verified',len(records))


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:tum(sys.argv[1])
