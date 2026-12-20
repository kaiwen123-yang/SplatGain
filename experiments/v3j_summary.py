"""Build an aggregate-only report. Do not pool different camera protocols."""
from pathlib import Path
from argparse import ArgumentParser
import csv
from experiments.v3j_media import ARMS
from experiments.v3e_paired import save


def combine(files):
    records={}
    for path in files:
        with path.open() as f:
            for r in csv.DictReader(f):
                key=(r['arm'],int(r['fold']))
                if key in records and records[key]!=r:
                    raise ValueError(f'inconsistent readout {key}')
                records[key]=r
    return records


def summary(a,b):
    rows=[]
    for protocol,data,keys in [('A',a,ARMS),('B',b,['evidence','go','physical','joint'])]:
        for arm in keys:
            r=data[arm,0]
            parts=[data[arm,n] for n in (1,2,3)]
            known=[398,372,388]
            if ([int(t['views']) for t in parts]!=known or int(r['views'])!=sum(known)
                    or int(r['valid'])!=182225898 or int(r['missing'])!=(5 if protocol=='A' else 29)):
                raise ValueError('unmatched coverage')
            if any(data['evidence',i][k]!=data[arm,i][k] for i in (1,2,3) for k in ('valid','missing')):
                raise ValueError('unpaired cameras')
            pooled=sum(float(t['mae_cm'])*int(t['hits']) for t in parts)/int(r['hits'])
            if abs(pooled-float(r['mae_cm']))>1.e-7:
                raise ValueError('pooled error mismatch')
            rows.append(dict(protocol=protocol,arm=arm,points=float(r['geometry'])+float(r['colour']),
                             **{f'lap{i+1}':v['mae_cm'] for i,v in enumerate(parts)},
                             **{k:v for k,v in r.items() if k not in ('arm','fold')}))
    return rows


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    main=combine([args.base/(f+'.csv') for f in ('main','self','guard','budget','visibility')])
    strict=combine([args.base/'independent/main.csv'])
    save(args.out,summary(main,strict))
