"""Separate signed depth failures and range-specific support. Missing pixels stay in the denominator."""
import os
from pathlib import Path
from statistics import mean
from experiments.v3h_stream_report import read,publish
from splatgain.v3_learn_data import TRAIN,DEV

PUB=Path('results/v3p')
DATA=Path(os.environ['DATA'])
COR=Path(os.environ['COR'])
KEYS=('valid','ok10','close','distant','miss','edge','edge10','near','near_ok10',
      'middle','middle_ok10','far','far_ok10','severe')


def counts(records):
    q={k:sum(int(v[k]) for v in records) for k in KEYS}
    assert sum(q[k] for k in ['ok10','close','distant','miss'])==q['valid']
    assert sum(q[k] for k in ['near','middle','far'])==q['valid']
    assert sum(q[k] for k in ['near_ok10','middle_ok10','far_ok10'])==q['ok10']
    return q


def main():
    results=[]
    table=read(PUB/'tum.csv')
    for t in table:
        a,k,s=t['arm'],t['seed'],t['scene']
        info=counts(read(DATA/f'scores/{s}/{a}_{k}/per_view.csv'))
        assert abs(100*info['ok10']/info['valid']-float(t['ok10_pct']))<1.e-8
        results.append(dict(scene=s,arm=a,seed=k,**info))
    for row in read(PUB/'corridor.csv'):
        if row['fold']=='0':continue
        a,n=row['arm'],row['fold']
        info=counts(read(COR/('limit' if a.startswith('limit_') else 'maps')/n/'vis'/a/'scores.csv'))
        assert abs(100*info['ok10']/info['valid']-float(row['ok10_pct']))<1.e-8
        results.append(dict(scene='lap'+n,arm=a,seed=0 if a in ('go','direct','directfix','directold','flexdirect','limit_direct') else 11,**info))
    assert len(results)==580
    publish(PUB,'depth_counts',results)
    for split,scenes in [('dev',DEV),('training',TRAIN),('corridor',('lap1','lap2','lap3'))]:
        for a in ['surface','coupled','direct','mlp','freeze','go','adaptive','revisit']:
            q=[v for v in results if v['scene'] in scenes and v['arm']==a]
            def risk(num,den):
                if split=='corridor':return 100*sum(r[num] for r in q)/sum(r[den] for r in q)
                return mean(100*r[num]/r[den] for r in q if r[den])
            print(split,a,*[round(risk(t,'valid'),6) for t in ['close','distant','miss','severe']],
                 *[round(risk(t+'_ok10',t),6) for t in ['near','middle','far']])


if __name__=='__main__':main()
