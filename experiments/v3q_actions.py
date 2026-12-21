"""How much of the physical intervention budget is actually shared between the editors?"""
from pathlib import Path
import os
import numpy as np
from experiments.v3q_protocol import read,publish,PUB
from splatgain.v3q_policy import NAMES
COR=Path(os.environ['COR'])


def run():
    results=[];counts=[]
    for n in (1,2,3):
        d=COR/f'maps/{n}'
        logs=read(d/'decisions.csv')
        assert len({r['sites'] for r in logs})==1
        data={}
        for v in logs:
            a=v['arm']
            with np.load(d/f'maps/{a}/edit.npz') as z:
                x,y=z['actions'],z['kept']
                assert np.all((y<0)|(x==y))
                data[a]=y
            retained=0
            for k in range(6):
                old=(x==k).sum()
                kept=(y==k).sum()
                retained+=(2+int(k>=4))*kept
                counts.append(dict(fold=n,arm=a,action=k,proposed=int(old),retained=int(kept),withdrawn=int(old-kept),
                           rows=int(kept)*(2+int(k>=4))))
            assert retained==int(v['retained'])
        for a,b in [('joint','direct'),('joint','mlp'),('joint','additive'),('joint','freeze'),('joint','fullstep'),
                   ('joint','blind'),('joint','skip'),('joint','static'),('joint','local')]:
            x,y=data[a],data[b]
            both=(x>=0)&(y>=0)
            union=(x>=0)|(y>=0)
            results.append(dict(fold=n,arm=a,other=b,blocks=len(x),matched_blocks=int((x==y).all(1).sum()),
                common=int(both.sum()),same_action=int(((x==y)&both).sum()),different=int(((x!=y)&both).sum()),
                common_birth=int(((x>=4)&(y>=4)).sum()),union=int(union.sum()),
                jaccard=float(both.sum()/union.sum())))
    publish(PUB,'action_counts',counts)
    publish(PUB,'action_overlap',results)
    for a in ('joint','mlp','direct'):
        print(a,[sum(x['retained'] for x in counts if x['action']==k and x['arm']==a) for k in range(6)])
    for b in ('mlp','direct','additive','blind'):
        print(b,*[sum(x[k] for x in results if x['other']==b) for k in ('common','same_action','different','common_birth','union')])


if __name__=='__main__':run()
