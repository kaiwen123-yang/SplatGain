"""Read sealed maps through the same evaluator. No pose or model fitting."""
import os,sys,json
from pathlib import Path
from experiments.v3o_controls import metric,evaluate,read
from experiments.v3j_protocol import queries
from experiments.v3h_render import digest
from experiments.v3h_stream_report import publish
from experiments.v3l_external import SCENES

V=Path(os.environ['VP'])
D=Path(os.environ['DATA'])
C=Path(os.environ['COR'])
P=Path(os.environ['PREV'])
PUB=Path(__file__).resolve().parents[1]/'results/v3q'
REF=[('go',0),('plain',0)]+[(a,k) for a in ('coupled','adaptive') for k in (11,29,47)]


def directory(s,a,k):
    if a=='go':return P/'run/external'/s
    return (P if a=='plain' else V)/f'run/maps/{s}/{a}_{k}'


def tum(s):
    net=metric()
    for a,k in REF:
        dest=D/f'scores/{s}/{a}_{k}'
        dest.mkdir(exist_ok=True,parents=True)
        if not (dest/'summary.csv').exists():
            evaluate(s,a,k,directory(s,a,k),dest,net,save_views=a in ('coupled','adaptive') and k==11)
        q,=read(dest/'summary.csv')
        orig=(P if a=='plain' else V)/f'run/scores/{s}/{a}_{k}'
        r,=read(orig/'summary.csv')
        assert all(q[t]==r[t] for t in ('queries','valid','views','track','writes','map_sha','gsplat'))
        assert all(abs(float(q[t])-float(r[t]))<1.e-6 for t in ('mae_cm','ok10_pct','psnr'))
        if a=='go':
            for row in read(dest/'per_view.csv'):
                name=row['index']+'.npz'
                if not (dest/name).exists():os.link(orig/name,dest/name)
        print('verified',s,a,k,flush=True)


def collect():
    rows=[]
    for s in SCENES:
        for a,k in REF:
            q,=read(D/f'scores/{s}/{a}_{k}/summary.csv')
            rows.append({i:q[i] for i in ('scene','arm','seed','views','valid','mae_cm','ok10_pct','psnr','track','queries','map_sha')})
    links=0
    for n in (1,2,3):
        for a in ('go','coupled','adaptive'):
            d=C/f'maps/{n}/vis/{a}'
            ref=V/f'corridor/maps/{n}/vis/{a}'
            q,=read(d/'summary.csv')
            r,=read(ref/'summary.csv')
            z,b=[json.loads((p/'rendered.json').read_text()) for p in [d,ref]]
            assert all(z[t]==b[t] for t in ['track','views','model','inputs','queries','gsplat','K','missing'])
            assert all(abs(float(q[t])-float(r[t]))<1.e-6 for t in ('valid','mae_cm','ok10_pct','psnr'))
            rows.append(dict(scene=f'lap{n}',arm=a,seed=0 if a=='go' else 11,views=q['views'],valid=q['valid'],
                  mae_cm=q['mae_cm'],ok10_pct=q['ok10_pct'],psnr=q['psnr'],track=z['track'],queries=z['views'],map_sha=z['model']))
            if a=='go':
                for i in queries(n):
                    x,y=d/str(i),ref/str(i)
                    if not x.samefile(y) and digest(x)==digest(y):
                        temp=x.with_suffix('.share')
                        os.link(y,temp)
                        temp.replace(x)
                    if x.samefile(y):links+=1
    assert len(rows)==65
    publish(PUB,'references',rows)
    print('verified',len(rows),'shared',links)


if __name__=='__main__':
    if sys.argv[1]=='collect':collect()
    else:tum(sys.argv[1])
