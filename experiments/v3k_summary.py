"""Pair all held-out traversals. Never average camera protocols or silently drop lost images."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from experiments.v3j_protocol import queries
from experiments.v3j_score import summary,read,collect
from experiments.v3h_stream_report import publish
from experiments.v3h_render import digest

MAIN=['joint','go','direct','mlp','split']
MODES={name:MAIN for name in ('old','correct','verify')}


def compare(out,base,old,new,extra):
    folders={'old':old,'correct':new,'verify':extra}
    result=[]
    paired=[]
    qualified=[]
    for n in (1,2,3):
        subset=queries(n)
        valid=[np.isfinite(np.load(root/str(n)/'queries.npy')[subset,0,0]) for root in folders.values()]
        if not np.array_equal(valid[1],valid[2]):raise ValueError('changed missing poses')
        qualified.extend(np.array(subset)[np.logical_and.reduce(valid)].tolist())
    for protocol,arms in MODES.items():
        root=base/protocol
        camera=folders[protocol]
        table=collect(root,arms,control='joint')
        allowed=set(qualified)
        for arm in arms:
            all_rows=[]
            for n in (1,2,3):
                d=root/str(n)/'vis'/arm
                m=json.loads((d/'rendered.json').read_text())
                if m['views']!=digest(camera/str(n)/'queries.npy'):raise ValueError('camera changed')
                if protocol=='verify':
                    other=json.loads((base/'correct'/str(n)/'vis'/arm/'rendered.json').read_text())
                    if any(other.get(k)!=m.get(k) for k in ('model','inputs','track','background','points','extra_points')):
                        raise ValueError('localization changed map')
                all_rows+=read(d)
            chosen=[r for r in all_rows if r['index'] in allowed]
            if len(chosen)!=len(qualified):raise ValueError('unexpected subset')
            paired.append(dict(protocol=protocol,arm=arm,**summary(chosen)))
            part=[r for r in table if r['arm']==arm and r['fold']!=0]
            row,=[r for r in table if r['arm']==arm and r['fold']==0]
            if row['valid']!=182225898 or row['views']!=1158:
                raise ValueError('denominator changed')
            result.append(dict(protocol=protocol,**row,points=row['geometry']+row['colour'],
                **{f"lap{r['fold']}":r['mae_cm'] for r in part}))
        publish(out,protocol+'_details',table)
    publish(out,'summary',result)
    columns=('protocol','arm','views','valid','hits','missing','lap1','lap2','lap3','mae_cm',
             'ok10_pct','miss_pct','edge10_pct','psnr','ssim','lpips','points')
    publish(out,'report',[{k:r[k] for k in columns} for r in result])
    publish(out,'shared',paired)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('out','base','old','new','extra'):p.add_argument(k,type=Path)
    compare(**vars(p.parse_args()))
