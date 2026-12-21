"""Fold-balanced and ray-pooled diagnostics, with a clear split between fit and non-fit times."""
from statistics import median
from pathlib import Path
from experiments.v3h_stream_report import read,publish

ROOT=Path('results/v3q')


def run():
    q=read(ROOT/'counterfactual.csv')
    keys={}
    for v in q:keys.setdefault((v['scene'],v['index']),{})[v['mode']]=v
    assert len(keys)==344 and all(len(x)==5 for x in keys.values())
    rows=[]
    segments=[('fit',lambda s,role:role=='fit'),('dev',lambda s,role:s.startswith('1_')),
              ('train_other',lambda s,role:role=='diagnostic' and not s.startswith('1_'))]
    for split,match in segments:
        block=[v for (s,_),v in keys.items() if match(s,v['none']['role'])]
        for a,b in [('none','old'),('none','both'),('old','pose'),('old','child'),('child','both'),('pose','both')]:
            def delta(t):return [float(v[b][t])-float(v[a][t]) for v in block]
            forecast,actual=delta('linear'),delta('rendered')
            assert not any(delta('valid4')) and not any(delta('valid8'))
            rows.append(dict(split=split,control=a,method=b,n=len(block),predicted_win=sum(t>0 for t in forecast),
                        actual_win=sum(t>0 for t in actual),false_gain=sum(x>0>y for x,y in zip(forecast,actual)),
                        predicted_median=median(forecast),actual_median=median(actual),correct4_delta=sum(delta('ok4')),
                        correct8_delta=sum(delta('ok8')),delta4_pp=100*sum(delta('ok4'))/sum(int(v[b]['valid4']) for v in block),
                        delta8_pp=100*sum(delta('ok8'))/sum(int(v[b]['valid8']) for v in block)))
    publish(ROOT,'attribution',rows)
    data=read(ROOT/'direction.csv')
    probe=[]
    for split,match in segments[1:]:
        for variant in ['old','child']:
            for step in sorted(set(float(v['step']) for v in data)):
                cases=[v for v in data if match(v['scene'],'diagnostic') and v['variant']==variant and float(v['step'])==step]
                def total(t):return sum(float(r[t]) for r in cases)
                assert abs(total('gain')-total('gain_same')-total('gain_switched'))<.003
                probe.append(dict(split=split,variant=variant,step=step,n=len(cases),wins=sum(float(r['gain'])>1.e-5 for r in cases),
                   **{t:total(t) for t in ['support','changed_owner','gain','gain_same','gain_switched','gain_reoptimized',
                                         'success_delta','lost_hit','new_hit']}))
    publish(ROOT,'direction_summary',probe)


if __name__=='__main__':run()
