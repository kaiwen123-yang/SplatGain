"""Evaluate the held spatial prediction against delayed sensor benefits, after all actions are locked."""
from pathlib import Path
import os
from experiments.v3h_stream_report import read,publish
from experiments.v3l_external import SCENES
from splatgain.v3_learn_data import TRAIN


def run():
    results=[]
    source=Path(os.environ['DATA'])/'output'
    for s in SCENES:
        rows=read(source/f'camera_{s}.csv')
        for h in ('4','8'):
            b={r['window']:r for r in rows if r['h']==h and r['mode']=='frozen'}
            for mode in ('trust','cap20','cap5','cap1'):
                for r in rows:
                    if r['h']!=h or r['mode']!=mode:continue
                    v=b[r['window']]
                    assert r['pixels']==v['pixels'] and r['retained']==v['retained']=='48'
                    def correct(x):return int(x['correct'])-int(x['damaged'])
                    def depth(x):return float(x['gain'])-float(x['harm'])
                    results.append(dict(scene=s,split='dev' if s not in TRAIN else 'training',h=h,
                       prefix=r['window'],mode=mode,admitted=int(r['admitted']),saturated=int(r['cap20']),
                       local_mm=r['improvement'],valid=int(r['pixels']),success_delta=correct(r)-correct(v),
                       reduced_harm=int(v['damaged'])-int(r['damaged']),gain_m=depth(r)-depth(v)))
    assert len(results)==672
    publish(Path('results/v3o'),'trust_validation',results)
    for h in ('4','8'):
        for split in ('dev','training'):
            for mode in ('trust','cap20','cap1'):
                active=[q for q in results if q['h']==h and q['split']==split and q['mode']==mode and q['admitted']]
                assert all(float(q['local_mm'])>0 for q in active)
                print(h,split,mode,'n',len(active),'depth wins',sum(q['gain_m']>1.e-6 for q in active),
                      'success +/-',sum(q['success_delta']>0 for q in active),sum(q['success_delta']<0 for q in active))
    assert all(q['success_delta']==0 and abs(q['gain_m'])<1.e-8 for q in results
               if q['mode']=='trust' and not q['admitted'])


if __name__=='__main__':run()
