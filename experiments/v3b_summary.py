"""Recompute the offline common-hit contrast and the four-scene macro table."""
from argparse import ArgumentParser
from collections import defaultdict
from math import fsum
from pathlib import Path
from statistics import mean

from experiments.v3b_report import save,read

SCENES=('1_desk','1_desk2','1_xyz','1_room')
METRICS=('hit_l1_cm','ok2_pct','ok5_pct','ok10_pct','miss_pct','near_pct','far_pct',
         'edge2_pct','psnr_db','ssim','l1_miss1m_cm')


def common(rows, expected):
    groups=defaultdict(list)
    for r in rows:
        for arm,count in [(r['before'],'before_ok'),(r['after'],'after_ok')]:
            q=expected[r['scene'],arm,r['index']]
            if (int(r['valid'])!=int(q['valid']) or int(q['ok2'])!=int(r[count]) or
                    int(q['hit'])!=int(r['common'])+int(r['lost' if count=='before_ok' else 'added'])):
                raise ValueError('pixel ledger disagrees with readout')
        if int(r['after_ok'])-int(r['before_ok'])!=int(r['fixed'])-int(r['broken']):
            raise ValueError('incorrect net change')
        groups[r['scene'],r['before'],r['after']].append(r)
    for (scene,before,after),part in sorted(groups.items()):
        keys=[i for s,arm,i in expected if s==scene and arm==before]
        if sorted(keys)!=sorted(r['index'] for r in part):
            raise ValueError('missing comparison')
        out={k:sum(int(r[k]) for r in part) for k in
             ('valid','common','lost','added','fixed','broken','before_ok','after_ok')}
        # Keep the published decimals independent of Python's float sum implementation.
        first,second=[100*fsum(float(r[k+'_m']) for r in part)/out['common'] for k in ('before','after')]
        yield dict(scene=scene,before=before,after=after,views=len(part),**out,
                   before_common_cm=first,after_common_cm=second,delta_cm=second-first,
                   delta_ok2_pp=100*(out['fixed']-out['broken'])/out['valid'])


def summarize(root,out):
    expected={}
    macro=[]
    for folder in ['coupled','witness']:
        for k in ['queries','transplant_views']:
            for r in read(root/folder/(k+'.csv')):
                if r['projection']=='bounded' and r.get('clock','final')=='final':
                    arm=('pose_' if k.startswith('transplant') else '')+r['arm']
                    expected[r['scene'],arm,r['index']]=r
        groups=defaultdict(list)
        for r in read(root/folder/'quality.csv'):
            groups[r['clock'],r['projection'],r['arm']].append(r)
        for (clock,projection,arm),part in sorted(groups.items()):
            if sorted(r['scene'] for r in part)!=sorted(SCENES):
                raise ValueError('missing scene')
            macro.append(dict(clock=clock,projection=projection,arm=arm,scenes=len(part),
                              **{k:mean(float(r[k]) for r in part) for k in METRICS}))
    result=list(common(read(root/'pixels.csv'),expected))
    if len(result)!=32 or len(macro)!=20:
        raise ValueError('incomplete design')
    out.mkdir(exist_ok=True,parents=True)
    save(out/'common.csv',result)
    save(out/'macro.csv',macro)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('results/v3b/system'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    summarize(a.source,a.out)
