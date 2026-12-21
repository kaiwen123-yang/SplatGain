"""Decompose the gate and ranking errors with identical proposals at identical sensor prefixes."""
import numpy as np
from statistics import mean
from experiments.v3t_forks import read,publish,TRAIN,SCENES,PUB,NAMES
from splatgain.v3t_learn import SEEDS

def decompose():
    data=read(PUB/'diagnostic.csv')
    bank={(r['scene'],r['seed'],r['h'],r['index'],r['arm']):r for r in data}
    assert len(bank)==2688
    evidence=[]
    for r in data:
        if r['arm']!='selective':continue
        key=tuple(r[t] for t in ('scene','seed','h','index'))
        forced=bank[key+('force',)]
        open_=bank[key+('open',)]
        assert r['choice'] in ('D',forced['choice']) and open_['choice'] in ('D',forced['choice'])
        assert r['score']==forced['score']==open_['score']
        act=r['choice']!='D'
        observed=lambda v:int(v['fixed'])-int(v['damaged'])
        gain=observed(forced)
        high=int(r['upper'])
        chosen=observed(r)
        assert chosen==(gain if act else 0)
        # Oracle decomposition on a common pixel denominator. Never an executable policy.
        best=max(gain,0)
        gate=best-chosen
        rank=high-best
        assert min(gate,rank)>=0 and gate+rank==high-chosen
        evidence.append(dict(scene=key[0],seed=key[1],h=key[2],index=key[3],forced=forced['choice'],
           activated=int(act),score=r['score'],threshold=r['threshold'],valid=int(r['valid']),
           true_positive=int(act and gain>0),false_positive=int(act and gain<0),
           true_negative=int(not act and gain<0),false_negative=int(not act and gain>0),tie=int(gain==0),
           benefit=chosen,open_benefit=observed(open_),forced_benefit=gain,
           protected=max(-gain,0)*(not act),missed=max(gain,0)*(not act),gate_loss=gate,
           ranking_loss=rank,oracle=high,correct=int(r['fixed']),damaged=int(r['damaged'])))
    assert len(evidence)==336
    rows=[]
    sums=('activated','true_positive','false_positive','true_negative','false_negative','tie')
    ppm=('benefit','forced_benefit','open_benefit','protected','missed','gate_loss','ranking_loss','oracle')
    for split in ('dev','training'):
        for h in ('4','8'):
            q=[v for v in evidence if (v['scene'] in TRAIN)==(split=='training') and v['h']==h]
            parts=[[v for v in q if v['scene']==s and int(v['seed'])==k] for s in sorted({v['scene'] for v in q}) for k in SEEDS]
            assert all(len(z)==8 for z in parts)
            def score(name):return mean(100*sum(t[name] for t in z)/sum(t['valid'] for t in z) for z in parts)
            result=dict(split=split,h=h,windows=len(q),**{k:sum(t[k] for t in q) for k in sums},**{k:score(k) for k in ppm})
            assert abs(result['oracle']-result['benefit']-result['gate_loss']-result['ranking_loss'])<1.e-8
            rows.append(result)
            print(result,flush=True)
    publish(PUB,'gate_diagnostic',rows)
    publish(PUB,'gate_cases',evidence)
if __name__=='__main__':decompose()
