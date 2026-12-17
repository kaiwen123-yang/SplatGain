"""Pose-only input diagnostics. Never pool these runs with the formal system time."""
from argparse import ArgumentParser
from pathlib import Path
import json
from experiments.v3d_input import records
from experiments.v3d_track import parse,measures
from experiments.v3b_report import save,read
from splatgain.v3.tum import poses


def run(a):
    src=list(records(a.sensors))
    tr=parse(a.path,'stereo',src)
    ref=poses(a.root,[x['timestamp'] for x in src])
    gt={int(x['id']):ref[x['timestamp']] for x in src if x['timestamp'] in ref}
    ids=sorted(set(gt)&set(tr['issued'])&set(tr['final']))
    row=dict(scene=a.root.name.split('freiburg')[-1],case=a.label,sensor=len(src),
             manifest=a.digest,returned=len(tr['issued']),common=len(ids),
             extra_callbacks=tr['issued_duplicates'])
    for mode in ('issued','final'):
        row.update({mode+'_'+k:v for k,v in measures(tr[mode],gt,ids).items()})
    if (a.path/'measure.csv').exists():
        row['clients_max']=max(int(r['gpu_clients']) for r in read(a.path/'measure.csv'))
    print(row)
    if a.out:
        save(a.out,[row])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('root','sensors','path','out'):
        p.add_argument('--'+k,type=Path,required=k!='out')
    p.add_argument('--label',required=True)
    p.add_argument('--digest',required=True)
    run(p.parse_args())
