"""Scope the room sign reversal and the two-by-two exchange between site and action."""
from pathlib import Path
from math import isclose
from statistics import mean
from experiments.v3j_learn_sensitivity import exposure
from experiments.v3h_stream_report import read,publish


def allocation(value):
    d,v,a,j=[value[k] for k in ('direct','site','act','split')]
    site=.5*((d-v)+(a-j))
    action=.5*((d-a)+(v-j))
    if not isclose(site+action,d-j,abs_tol=1.e-8):
        raise ValueError('round trip failed')
    return site,action,v+a-d-j


def report(out,maps):
    rows=read(out/'stream_detail.csv')
    measurements=[]
    for scene in sorted(set(r['scene'] for r in rows)):
        for seed in (11,29,47):
            def table(arm):
                n=0 if arm=='direct' else seed
                return read(maps/scene/f'{arm}_{n}'/'scores.csv')
            for control in ('direct','mlp','one'):
                effect=exposure(table(control),table('split'))
                for mode in ('raw','bounded'):
                    scores={r['arm']:10*float(r['mae_cm']) for r in rows if r['scene']==scene and
                         r['readout']==mode and int(r['seed']) in (0,seed)}
                    if not isclose(scores[control]-scores['split'],effect[mode+'_mm'],abs_tol=1.e-8):
                        raise ValueError('mismatched contributions')
                measurements.append(dict(scene=scene,seed=seed,control=control,**effect))
    publish(out,'sensitivity',measurements)
    branches=[]
    for mode in ('raw','bounded'):
        for scene in sorted(set(r['scene'] for r in rows)):
            for seed in (11,29,47):
                scores={r['arm']:10*float(r['mae_cm']) for r in rows if r['scene']==scene and
                         r['readout']==mode and int(r['seed']) in (0,seed)}
                x,y,z=allocation(scores)
                branches.append(dict(scene=scene,seed=seed,readout=mode,site_mm=x,action_mm=y,
                                   interaction_mm=z,total_mm=x+y))
    publish(out,'factorial',branches)
    for m in ('raw','bounded'):
        for cond in (False,True):
            data=[r for r in branches if r['readout']==m and (not cond or r['scene']!='1_room')]
            print(m,'no room' if cond else 'all',*[round(mean(r[k] for r in data),6)
                  for k in ('site_mm','action_mm','interaction_mm','total_mm')])


if __name__=='__main__':
    report(Path('output'),Path('maps'))
