"""Decompose full cubes. Equal scene weighting for TUM, pooled valid pixels for the corridor."""
from pathlib import Path
from itertools import permutations,product
from statistics import mean
import sys,os
import numpy as np
from experiments.v3h_stream_report import read,publish

PUB=Path(__file__).resolve().parents[1]/'results/v3r'
FEATURES=('location_review','same_cost_action','precision')
BINARY=list(product((0,1),repeat=3))


def decompose(scores,other):
    # Mean over all six replacement orders, including interactions.
    def pick(mask):return scores[''.join('t' if i else other for i in mask)]
    effects=[[] for _ in range(3)]
    for order in permutations(range(3)):
        m=[0,0,0]
        for j in order:
            old=pick(m)
            m[j]=1
            effects[j].append(pick(m)-old)
    row={}
    total=pick([1]*3)-pick([0]*3)
    assert abs(sum(map(mean,effects))-total)<1.e-9
    out=dict(baseline=pick([0]*3),full=pick([1]*3),change=total)
    for j,name in enumerate(FEATURES):
        contrasts=[]
        for bits in BINARY:
            if bits[j]:continue
            v=list(bits);v[j]=1
            contrasts.append(pick(v)-pick(bits))
        row[name]=mean(effects[j])
        row[name+'_min']=min(contrasts)
        row[name+'_max']=max(contrasts)
        row[name+'_positive']=sum(q>0 for q in contrasts)
    return dict(**out,**row)


def effects(records,group,label):
    rows=[]
    for source,metric in records:
        for origin in 'dm':
            for name,v in source.items():
                rows.append(dict(protocol=group,scope=name,other=origin,metric=metric,**decompose(v,origin)))
    publish(PUB,label,rows)
    for row in rows:
        if row['scope'] in ('dev','fold0') and row['metric'] in ('ok10_pct','net_pp'):
            print(group,row['scope'],row['other'],*[round(row[k],7) for k in ('change',*FEATURES)])


def tum():
    records=read(PUB/'tum.csv')
    rows=[]
    for metric in ('ok10_pct','edge10_pct','mae_cm','miss_pct','psnr','lpips','fix_pp','harm_pp'):
        scenes=sorted({r['scene'] for r in records})
        arms=sorted({r['arm'] for r in records})
        source={}
        for name in scenes+['dev','training']:
            scene=[s for s in scenes if name==s or name==('dev' if s.startswith('1_') else 'training')]
            for k in ('11','29','47','mean'):
                q=[r for r in records if r['scene'] in scene and (k=='mean' or r['seed'] in ('0',k))]
                source[name+('' if k=='mean' else '_'+k)]={a:mean(float(r[metric]) for r in q if r['arm']==a) for a in arms}
        rows.append((source,metric))
    effects(rows,'stream','effects')


def events():
    C=Path(os.environ['COR'])
    rows=[]
    for n in [1,2,3,'all']:
        d=C/f'maps/{n}'
        data={}
        for r in read(d/'decisions.csv'):
            a=r['arm']
            with np.load(d/f'maps/{a}/edit.npz') as f:
                data[a]=(f['actions'],f['kept'],f['pose'])
        for left,right in [('ttt','ddd'),('ttt','mmm'),('ttt','joint'),('ddd','direct'),('mmm','mlp')]+(
                [(a,b) for c in 'dm' for a,b in [('ttt',c+'tt'),('ttt','t'+c+'t'),('ttt','tt'+c)]] if n!='all' else []):
            A,B=data[left],data[right]
            if left=='ttt' and right in ('joint','ttd','ttm'):assert np.array_equal(A[0],B[0])
            if left=='ttt' and right in ('tdt','tmt'):
                assert np.array_equal(A[0]>=0,B[0]>=0) and np.array_equal(A[0]>=4,B[0]>=4)
            for k in (0,1):
                x,y=A[k],B[k]
                both=(x>=0)&(y>=0)
                either=(x>=0)|(y>=0)
                same=both&(x==y)
                rows.append(dict(fold=n,arm=left,other=right,stage=('proposal','retained')[k],
                            blocks=len(x),left=int((x>=0).sum()),right=int((y>=0).sum()),
                            matched=int(both.sum()),same_action=int(same.sum()),iou=both.sum()/either.sum(),
                            action_agreement=same.sum()/both.sum(),width=int((x==2).sum()),
                            thin=int((x==1).sum()),undo=int((x==3).sum()),child=int((x>=4).sum()),
                            changed_blocks=int((x!=y).any(1).sum())))
    publish(PUB,'overlap',rows)


def corridor():
    records=read(PUB/'corridor.csv')
    rows=[]
    for metric in ('ok10_pct','edge10_pct','mae_cm','miss_pct','psnr','lpips'):
        data={}
        for fold in '0123':
            data['fold'+fold]={r['arm']:float(r[metric]) for r in records if r['fold']==fold and r['build']=='P1' and r['readout']=='X1'}
        rows.append((data,metric))
    effects(rows,'corridor','effects_folds')
    events()


def matched():
    records=read(PUB/'matched.csv')
    scenes=sorted({r['scene'] for r in records})
    arms=sorted({r['arm'] for r in records})
    pooled=[]
    for h in ('4','8'):
        rows=[]
        for metric in ('net_pp','corrected','damaged','gain_cm'):
            data={}
            for name in scenes+['dev','training']:
                scene=[s for s in scenes if name==s or name==('dev' if s.startswith('1_') else 'training')]
                q=[r for r in records if r['scene'] in scene and r['h']==h]
                data[name]={a:mean(float(r[metric]) for r in q if r['arm']==a) for a in arms}
                if name in ('dev','training'):
                    pooled.extend(dict(h=h,split=name,metric=metric,arm=a,value=v,
                                    relative_to_ttt=v-data[name]['ttt']) for a,v in data[name].items())
            rows.append((data,metric))
        effects(rows,'h'+h,'effects_h'+h)
    publish(PUB,'matched_macro',pooled)


if __name__=='__main__':dict(tum=tum,corridor=corridor,matched=matched)[sys.argv[1]]()
