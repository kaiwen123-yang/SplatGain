"""Identify which query frames account for the raw-vs-bounded depth reversal."""
from argparse import ArgumentParser
from math import fsum, isclose
from pathlib import Path
from statistics import mean

from experiments.v3h_stream_report import publish, read


def contribution(records, readout):
    rows = [r for r in records if r['readout']==readout]
    hits = sum(int(r['hit']) for r in rows)
    if not hits or len(rows)!=len(set(r['index'] for r in rows)) or any(
            r['scored']!='1' or int(r['index'])%40!=39 for r in rows):
        raise ValueError('wrong query set')
    return {int(r['index']):1000.*float(r['abs_m'])/hits for r in rows}


def exposure(direct, test):
    raw, bounded = {}, {}
    for readout, out in [('raw',raw),('bounded',bounded)]:
        reference = contribution(direct,readout)
        current = contribution(test,readout)
        if set(reference)!=set(current):
            raise ValueError('unmatched query rays')
        out.update({k:v-current[k] for k,v in reference.items()})
    if set(raw)!=set(bounded):
        raise ValueError('unmatched projections')
    reversal = {k:raw[k]-bounded[k] for k in raw}
    largest = max(reversal,key=lambda k:abs(reversal[k]))
    magnitude = fsum(abs(v) for v in reversal.values())
    return dict(queries=len(raw),raw_mm=fsum(raw.values()),bounded_mm=fsum(bounded.values()),
                reversal_mm=fsum(reversal.values()),abs_reversal_mm=magnitude,index=largest,
                top_reversal_mm=reversal[largest],top_share_pct=100.*abs(reversal[largest])/magnitude
                if magnitude else 0.)


def report(maps, out):
    cells = read(out/'stream_detail.csv')
    lookup = {(r['readout'],r['scene'],r['arm'],int(r['seed'])):float(r['mae_cm']) for r in cells}
    records = []
    for scene in ('1_desk','1_desk2','1_xyz','1_room'):
        direct = read(maps/scene/'direct_0'/'scores.csv')
        for arm in ('joint','distribution'):
            for seed in (11,29,47):
                rows = read(maps/scene/f'{arm}_{seed}'/'scores.csv')
                result = exposure(direct,rows)
                for mode in ('raw','bounded'):
                    truth = lookup[mode,scene,'direct',0]-lookup[mode,scene,arm,seed]
                    if not isclose(10*truth,result[mode+'_mm'],abs_tol=1.e-9):
                        raise ValueError('effect does not reproduce the official readout')
                records.append(dict(scene=scene,arm=arm,seed=seed,**result))
    publish(out,'sensitivity',records)
    for arm in ('joint','distribution'):
        for mode in ('raw','bounded'):
            field = mode+'_mm'
            group = [r for r in records if r['arm']==arm]
            print(arm,mode,'all',mean(r[field] for r in group),
                  'room',mean(r[field] for r in group if r['scene']=='1_room'),
                  'others',mean(r[field] for r in group if r['scene']!='1_room'))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--maps', type=Path, default=Path('maps'))
    p.add_argument('--out', type=Path, default=Path('results/v3j/learn'))
    args = p.parse_args()
    report(args.maps,args.out)
