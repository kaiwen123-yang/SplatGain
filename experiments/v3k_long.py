"""Temporal transport with identical long-eligible prefixes at every horizon."""
from pathlib import Path
from statistics import mean
import math
from experiments.v3h_stream_report import read,publish
from experiments.v3k_panel import CONDITIONS


def summarize():
    groups=[]
    labels=[(a,s) for a,s in CONDITIONS if a in ('direct','split','mlp','one','v3j','act','site','tied')]
    for f in sorted(Path('long').glob('*.csv')):
        records=read(f)
        legacy=read(Path('panel')/f.name)
        same=[r for r in records if int(r['step'])<=8]
        if len(records)!=len(labels)*6 or len(same)!=len(labels)*4:
            raise ValueError('missing branch')
        lookup={(r['arm'],r['seed'],r['step']):r for r in legacy}
        for row in same:
            if lookup[row['arm'],row['seed'],row['step']]!=row:
                raise ValueError('first eight steps changed')
        if (any(int(r['edits'])!=64 for r in records) or
            {(r['arm'],int(r['seed']),int(r['step'])) for r in records}!=
                {(a,s,h) for a,s in labels for h in [1,2,4,8,16,32]}):
            raise ValueError('missing horizon')
        groups+=records
    detail=[]
    for a,s in labels:
        for scene in ('desk','xyz'):
            for h in (1,2,4,8,16,32):
                rows=[r for r in groups if r['arm']==a and int(r['seed'])==s and r['scene']==scene
                      and int(r['step'])==h]
                def total(k):return math.fsum(float(r[k]) for r in rows)
                detail.append(dict(arm=a,seed=s,scene=scene,step=h,n=len(rows),rays=int(total('rays')),
                    changes=int(total('association_flip')),mae_mm=1000*total('abs_m')/total('hits'),
                    ok10_pct=100*total('ok10')/total('rays'),gain=total('gain')/total('seen'),
                    psnr=10*math.log10(3*total('rays')/total('sse'))))
    macro=[]
    for arm in dict.fromkeys(a for a,s in labels):
        for h in (1,2,4,8,16,32):
            selected=[r for r in detail if r['step']==h and r['arm']==arm]
            macro.append(dict(arm=arm,step=h,windows=sum(r['n'] for r in selected),
                **{k:mean(r[k] for r in selected) for k in ('mae_mm','ok10_pct','gain','psnr')}))
    publish(Path('output'),'long_detail',detail)
    publish(Path('output'),'long_macro',macro)
    print('branches',len(groups)//6,'horizons',len(groups),flush=True)


if __name__=='__main__':summarize()
