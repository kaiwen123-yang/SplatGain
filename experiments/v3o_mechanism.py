"""Separate group size, observer support and calibrated camera decisions from final quality."""
from pathlib import Path
import os
import numpy as np
from experiments.v3h_stream_report import read,publish

PUB=Path('results/v3o')
DATA=Path(os.environ['DATA'])


def run():
    rows=[]
    for rec in read(PUB/'seals.csv'):
        s,a,k=rec['scene'],rec['arm'],rec['seed']
        events=read(DATA/f'maps/{s}/{a}_{k}/events.csv')
        working=[v for v in events if v['tail']=='0']
        assert len(working)+1==len(events)
        def total(key):return sum(int(q.get(key,0)) for q in working)
        def values(key):return np.array([float(q[key]) for q in working])
        studied=[0 for _ in range(5)]
        for i in range(1,5):studied[i]=total(f'kept_{2*i}')
        saved=sum(2*i*n for i,n in enumerate(studied))
        assert saved==48*len(working)
        assert total('rolled')+total('waiting')==16*len(working)
        assert total('positive_uids')<=total('rolled')
        rows.append(dict(scene=s,split='dev' if s.startswith('1_') else 'training',arm=a,seed=k,
                   windows=len(working),initial=total('writes'),wait=total('waiting'),withdrawn=total('rolled'),
                   committed=saved,groups=total('groups'),above_pair=saved-2*studied[1],joint_actions=total('joint'),
                   positive_withdrawn=total('positive_uids'),negative_kept_groups=total('negative_kept'),
                   policy_changes=total('switches'),camera_admitted=total('admitted'),pre_admitted=total('pre_admitted'),
                   mean_mm=values('shift_mm').mean(),max_mm=values('shift_mm').max(),
                   cap20=int((values('shift_mm')>19.999).sum()),weak_baseline=int(((values('parallax')<.004)&
                    (values('tiles')>0)).sum()),weak_rank=int(((values('rank')<3)&(values('tiles')>0)).sum())))
    publish(PUB,'mechanism',rows)
    for tag in ['surface','pair','mlp','wait','mlpwait','directwait','trust','synchronized','directtrust','cap20']:
        subset=[q for q in rows if q['split']=='dev' and q['arm']==tag]
        def t(k):return sum(q[k] for q in subset)
        print(tag,t('windows'),t('wait'),t('withdrawn'),t('positive_withdrawn'),t('above_pair'),
              t('committed'),t('camera_admitted'),t('cap20'),round(sum(v['mean_mm']*v['windows'] for v in subset)/t('windows'),4))


if __name__=='__main__':run()
