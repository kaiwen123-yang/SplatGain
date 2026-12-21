"""Exact one-edit interventions at fixed history. Count regressions as well as local improvements."""
from pathlib import Path
import os
import numpy as np
from experiments.v3h_stream_report import read,publish

P=Path(__file__).resolve().parents[1]/'results/v3r'
D=Path(os.environ['DATA'])
CONTROLS=('joint','ddd','mmm','ttt_locked','ttt_uncut','ttt_no_second','ttt_swapD','ttt_swapM','ttt_keepD','ttt_keepM')


def collect():
    windows=read(P/'horizons.csv')
    table={(v['scene'],v['index'],v['seed'],v['h'],v['arm']):v for v in windows}
    assert len(table)==len(windows)==7952
    output=[]
    for split in ('dev','training'):
        for h in ('4','8'):
            for control in CONTROLS:
                examples=[]
                for (s,t,k,horizon,a),x in table.items():
                    if (s.startswith('1_')!=(split=='dev')) or horizon!=h or a!='ttt':continue
                    y=table[s,t,'0' if control=='ddd' else k,h,control]
                    assert x['valid']==y['valid']
                    if control.startswith('ttt_') and 'keep' not in control:assert x['children']==y['children']
                    delta=lambda key:float(x[key])-float(y[key])
                    net=delta('correct')-delta('damage')
                    used=int(x['refined'])
                    if control=='ttt_no_second' and not used:
                        assert all(delta(z)==0 for z in ['correct','damage','gain_m','matched','child_hits'])
                    examples.append(dict(scene=s,refined=used,valid=int(x['valid']),switch=int(x['switch']),
                                         correction=delta('correct'),damage=delta('damage'),net=net,
                                         gain=delta('gain_m'),child_hits=delta('child_hits'),matched=delta('matched')))
                assert len(examples)==(96 if split=='dev' else 72)
                for subset in (['all','accepted'] if control=='ttt_no_second' else ['all']):
                    q=[x for x in examples if subset=='all' or x['refined']]
                    pixels=sum(x['valid'] for x in q)
                    def total(k):return sum(x[k] for x in q)
                    scenes=[]
                    for scene in sorted(set(x['scene'] for x in q)):
                        z=[x for x in q if x['scene']==scene]
                        if sum(x['valid'] for x in z):
                            scenes.append(100.*sum(x['net'] for x in z)/sum(x['valid'] for x in z))
                    def avg(x):return x/pixels if pixels else ''
                    out=dict(split=split,h=h,arm='ttt',other=control,subset=subset,count=len(q),valid=pixels,
                        empty=sum(not x['valid'] for x in q),refined=total('refined'),winner=sum(x['net']>0 for x in q),
                        loser=sum(x['net']<0 for x in q),same=sum(x['net']==0 for x in q),scenes=len(scenes),
                        corrected=int(total('correction')),damaged=int(total('damage')),net=int(total('net')),
                        valid_pixel_pp=avg(100.*total('net')),window_pooled_scene_pp=np.mean(scenes) if scenes else '',
                        loss_reduction_cm=avg(100.*total('gain')),later_matches=int(total('matched')),child_hits=int(total('child_hits')))
                    output.append(out)
                    if split=='dev' and h=='8':print(control,subset,len(q),out['winner'],out['loser'],out['net'],out['valid_pixel_pp'])
    publish(P,'interventions',output)


if __name__=='__main__':collect()
