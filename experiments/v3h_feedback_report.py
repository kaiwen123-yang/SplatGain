"""Post-audit receipts for the independent fr1/desk tracking and mapping comparison."""
from pathlib import Path
from argparse import ArgumentParser
import csv
import math

from experiments.v3h_stream_report import read, publish


def collect(root,out):
    result=[]
    labels=['seed']+[f'{arm}_{seed}' for seed in (11,29,47) for arm in ('joint','diag')]
    if not (root/'done').exists():
        raise ValueError('unfinished feedback queue')
    expected=None
    for name in labels:
        folder=root/'1_desk'/name
        cfg,=read(folder/'done.csv')
        motion,=read(folder/'eval/motion.csv')
        quality=read(folder/'eval/quality.csv')
        trace=read(folder/'track.csv')
        times=[(int(r['index']),r['rgb_time'],r['depth_time']) for r in trace]
        if expected is None:
            expected=times
        if (len(trace)!=559 or expected!=times or any(t[0]%40==39 for t in times)
                or cfg['model']!=name or cfg['front']!='full' or cfg['anchors']!='fixed'
                or cfg['sync']!='1' or cfg['paced']!='0' or cfg['feedback']!='1'
                or cfg['delay']!=str(int(name!='seed')) or cfg['scheduled']!='72'):
            raise ValueError('changed experiment')
        after=[v for v in trace if int(v['prior_edit'])>0 and int(v['map_attached'] or 0)]
        used=sum(int(v['map_accepted'] or 0) for v in after)
        if used>int(cfg['map_feedback']):
            raise ValueError('bad feedback count')
        if {(r['projection'],r['clock']) for r in quality}!={(p,c) for p in ('original','bounded')
                                                               for c in ('prefix','final')}:
            raise ValueError('incomplete score set')
        for r in quality:
            if r['queries']!='14' or r['scored']!='14' or r['arm']!=name:
                raise ValueError('query coverage')
            result.append(dict(scene=cfg['scene'],arm=name,clock=r['clock'],projection=r['projection'],
                               poses=cfg['poses'],writes=cfg['integrations'],versions=cfg['edited_versions'],
                               feedback=cfg['map_feedback'],attached_edited=len(after),accepted_edited=used,
                               loops=cfg['loops'],revisions=cfg['revisions'],points=cfg['points'],
                               ate_cm=100*float(motion['ate_rmse_m']),
                               rpe_mm=1000*float(motion['rpe_translation_rmse_m']),
                               **{k:r[k] for k in ('queries','possible','hits','hit_l1_cm','l1_miss1m_cm',
                                   'ok2_pct','ok10_pct','near_pct','miss_pct','psnr_db')},
                               output_sha=cfg['sha']))
    if len(result)!=28 or len(set(r['output_sha'] for r in result))!=7:
        raise ValueError('expected seven different maps and 28 rows')
    out.mkdir(parents=True,exist_ok=True)
    publish(out,'feedback',result)
    print('verified seven feedback maps',flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    collect(a.root,a.out)
