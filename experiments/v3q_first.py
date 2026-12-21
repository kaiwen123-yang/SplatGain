"""First comparable seed. Verify counters before the pooled three-seed report."""
import os,json
from pathlib import Path
import torch,numpy as np
from experiments.v3q_report import quota,SCENES,DATA,PUB,read,publish,digest

TRIALS=(('direct',0),('skipdirect',0),('joint',11),('skip',11),('mlp',11),('skipmlp',11))


def verify():
    rows=[]
    for s in SCENES:
        for a,k in TRIALS:
            d=DATA/f'maps/{s}/{a}_{k}'
            v=json.loads((d/'done.json').read_text())
            logs=read(d/'events.csv')
            assert v['log']==digest(d/'events.csv') and v['edit']==digest(d/'edit.npz')
            with np.load(d/'edit.npz') as x:quota(a,x['actions'],x['kept'],logs)
            z,=read(DATA/f'scores/{s}/{a}_{k}/summary.csv')
            assert z['map_sha']==v['output_sha']
            active=logs[:-1]
            assert len(active)>0 and int(logs[-1]['tail'])==1
            rows.append(dict(scene=s,arm=a,seed=k,mature=len(active),**{n:sum(int(t[n]) for t in active) for n in
                    ['writes','retained','rolled','new','empty','stopped','positive_drop','negative_kept','moved','reduced']},
                    **{n:z[n] for n in ['ok10_pct','mae_cm','miss_pct','psnr','map_sha']}))
    assert len(rows)==42
    publish(PUB,'first_pass',rows)
    for a,k in TRIALS:
        part=[r for r in rows if r['arm']==a]
        print(a,*[sum(v[name] for v in part) for name in ['mature','writes','retained','rolled','new','empty','stopped','moved','reduced']])


if __name__=='__main__':verify()
