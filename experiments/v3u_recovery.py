"""Identify repair pixels already restored by D and the equal-parameter control."""
from pathlib import Path
import numpy as np
from statistics import mean
from experiments.v3u_report import DATA,locate,SEEDS,DEV,read,publish,PUB

def analyze():
    pop=np.array([x.bit_count() for x in range(256)],dtype='u1')
    def count(t):return int(pop[t].sum())
    records=[]
    for k in SEEDS:
        for scene in DEV:
            def read_mask(a):
                n=0 if a in ('ddd','fusion') else k
                root,key=locate(a,n)
                ref=root/f'scores/{scene}/{key}_{n}'
                meta,=read(ref/'summary.csv')
                assert meta['scene']==scene
                bits=np.fromfile(ref/'correct.bin','u1')
                assert abs(count(bits)*100./int(meta['valid'])-float(meta['ok10_pct']))<1.e-7
                return bits
            plain,s,t,u,d,m=map(read_mask,('fusion','snet','tnet','joint','ddd','pool'))
            previous=~plain&s&~t
            events=read(DATA/f'maps/{scene}/joint_{k}/events.csv')
            assert sum(int(x['tail']) for x in events)==1
            for control,other in [('ddd',d),('pool',m)]:
                both=count(previous&u&other)
                extra=count(previous&u&~other)
                foregone=count(previous&other&~u)
                neither=count(previous&~u&~other)
                total=count(previous)
                assert extra+foregone+both+neither==total
                records.append(dict(scene=scene,seed=k,control=control,windows=len(events)-1,
                    activated=sum(r['selected']!='D' for r in events),combo=sum(len(r['selected'])>1 for r in events),
                    extra_undo=sum(int(r['extra_drop']) for r in events),
                    target=total,both=both,only_joint=extra,only_control=foregone,neither=neither,
                    net=extra-foregone,recovery_pct=100*(both+extra)/total if total else ''))
    summary=[]
    for c in ('ddd','pool'):
        for k in (*SEEDS,0):
            q=[r for r in records if r['control']==c and (r['seed']==k or k==0)]
            totals={key:sum(r[key] for r in q) for key in ('windows','activated','combo','extra_undo','target','both','only_joint','only_control','neither','net')}
            summary.append(dict(control=c,seed=k,**totals,recovery_micro=100*(totals['both']+totals['only_joint'])/totals['target'],
                                control_micro=100*(totals['both']+totals['only_control'])/totals['target']))
    publish(PUB,'recovery_cases',records)
    publish(PUB,'recovery',summary)

if __name__=='__main__':analyze()
