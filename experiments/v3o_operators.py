"""Check what kind of group operator actually survives rollback in the three held laps."""
import os
from pathlib import Path
import numpy as np
from experiments.v3h_stream_report import read,publish
from splatgain.v3o_groups import K

PUB=Path('results/v3o')
COR=Path(os.environ['COR'])


def run():
    records=[]
    for r in read(PUB/'edits.csv'):
        n,a=r['fold'],r['arm']
        p=COR/f'maps/{n}/maps/{a}/edit.npz'
        with np.load(p) as z:
            w=2*z['weights'].astype(int)
            stage=z['actions']
            final=z['kept']
        assert ((final<0)|(final==stage)).all()
        for op,truth in [(stage,'writes'),(final,'retained')]:
            assert np.all((op>=-1)&(op<K))
            assert w[op>=0].sum()==int(r[truth])
        for i in range(K):
            for count in [2,4,6,8]:
                m=w==count
                proposed=int((m&(stage==i)).sum())
                kept=int((m&(final==i)).sum())
                records.append(dict(fold=n,arm=a,action=i,size=count,proposed=proposed,retained=kept,
                                    rolled=proposed-kept,retained_uids=count*kept))
    assert len(records)==2040
    publish(PUB,'operators',records)
    for a in ['surface','direct','mlp','wait','pair','dense','synchronized']:
        block=[v for v in records if v['arm']==a]
        def summary(z):
            return [sum(v[t] for v in z) for t in ('proposed','retained','retained_uids')]
        print(a,summary(block),summary([v for v in block if v['action']>=7]),
              summary([v for v in block if v['action']>=7 and v['size']>2]))


if __name__=='__main__':run()
