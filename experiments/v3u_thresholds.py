"""Sensitivity to depth tolerance, distance range and which scene was observed."""
from itertools import product
from statistics import mean
import numpy as np
from experiments.v3u_forks import SCENES,TRAIN,PUB,publish,read
from experiments.v3u_report import SEEDS,locate,DEV
METRICS=('ok2_pct','ok5_pct','ok10_pct','ok20_pct','ok50_pct','ok100_pct',
        'edge2_pct','edge5_pct','edge10_pct','near_ok10_pct','middle_ok10_pct','far_ok10_pct')
CORE=('joint','snet','tnet','ddd','pool','go','analytic','noregret','isolated','no_undo')
def bounds(values):
    # Enumerate paired scene resamples. With four development environments the interval is descriptive.
    v=np.asarray(values,float)
    resamples=np.asarray(list(product(range(len(v)),repeat=len(v))))
    lo,hi=np.quantile(v[resamples].mean(1),[.025,.975])
    return float(lo),float(hi)

def run():
    table={}
    for a in CORE:
        for s in SCENES:
            group=[]
            for k in ((0,) if a in ('ddd','analytic','go') else SEEDS):
                root,name=locate(a,k)
                row,=read(root/f'scores/{s}/{name}_{k}/summary.csv')
                assert row['arm']==name and row['scene']==s
                group.append(row)
            for measure in METRICS:
                v=[float(x[measure]) for x in group if x[measure] and np.isfinite(float(x[measure]))]
                if len(v)==len(group):table[s,a,measure]=mean(v)
    results=[]
    for split,sites in [('dev',DEV),('training',TRAIN)]:
        for m in METRICS:
            for a in CORE[1:]:
                scenes=[s for s in sites if (s,a,m) in table and (s,'joint',m) in table]
                if not scenes:continue
                delta=[table[s,'joint',m]-table[s,a,m] for s in scenes]
                lo,hi=bounds(delta)
                results.append(dict(split=split,metric=m,control=a,scenes=len(scenes),
                    joint=mean(table[s,'joint',m] for s in scenes),control_pct=mean(table[s,a,m] for s in scenes),
                    shift_pp=mean(delta),lo_scene_pp=lo,hi_scene_pp=hi,wins=sum(v>0 for v in delta)))
    for r in results:
        if r['metric']!='ok10_pct':continue
        p,=[x for x in read(PUB/'paired.csv') if x['split']==r['split'] and x['metric']==r['metric'] and x['arm']=='joint' and x['control']==r['control']]
        assert abs(float(p['improvement'])-r['shift_pp'])<1.e-8
    publish(PUB,'tolerance',results)
    print('paired rows',len(results))
if __name__=='__main__':run()
