"""Joint success and failure counts per held-out RGB-D view, with no frame filtering."""
from argparse import ArgumentParser
from pathlib import Path
import csv

from experiments.v3e_measure import FRAMES
from experiments.v3e_paired import save


def read(root,name):
    with (root/name/'scores.csv').open() as f:
        data=list(csv.DictReader(f))
    if tuple(int(r['index']) for r in data)!=FRAMES:
        raise ValueError('unpaired queries')
    return data


def wins(trial,control):
    result=dict(views=0,both=0,only_depth=0,only_rgb=0,neither=0,unpaired_hit=0,
                all_quality=0,depth_better=0,depth_tie=0,rgb_better=0,rgb_tie=0)
    for a,b in zip(trial,control,strict=True):
        if any(a[k]!=b[k] for k in ('index','channels','valid')):
            raise ValueError('exposures differ')
        result['views']+=1
        if not int(a['hit']) or not int(b['hit']):
            result['unpaired_hit']+=1
            continue
        a1=float(a['abs_m'])/int(a['hit'])
        b1=float(b['abs_m'])/int(b['hit'])
        geom=a1<b1
        rgb=float(a['sse'])<float(b['sse'])
        result['depth_better']+=geom
        result['rgb_better']+=rgb
        result['depth_tie']+=a1==b1
        result['rgb_tie']+=a['sse']==b['sse']
        key=(('both' if rgb else 'only_depth') if geom else ('only_rgb' if rgb else 'neither'))
        result[key]+=1
        result['all_quality']+=int(geom and rgb and int(a['ok10'])>int(b['ok10'])
            and float(a['ssim'])>float(b['ssim']) and float(a['lpips'])<float(b['lpips']))
    if sum(result[k] for k in ('both','only_depth','only_rgb','neither','unpaired_hit'))!=result['views']:
        raise ValueError('non-exhaustive counts')
    return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('first','second','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    table=[]
    for track,folder in [('fixed',a.first),('revised',a.second)]:
        for name in ('evidence_rgb','small_rgb','evidence_tier'):
            for ref in ('rich8','go_shared'):
                table.append(dict(track=track,arm=name,reference=ref,**wins(read(folder,name),read(folder,ref))))
    save(a.out,table)
