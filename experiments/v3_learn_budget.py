"""Real write budget sweep with one frozen 1024-token geo checkpoint (seed 11)."""
from argparse import ArgumentParser
from math import log10
from pathlib import Path

from experiments.s9_report import read,save


def summarize(baseline,source,target):
    scores,actions,table = [],[],[]
    for scene,n in (('desk',14),('xyz',19)):
        expected = []
        for tokens in (1024,0,2048,4096,8192):
            training_default = tokens==1024
            t = tokens or 1024
            dst = baseline/f'1_{scene}_geo_11' if training_default else source/f'1_{scene}_geo_{t}'
            cap = 256 if tokens else 0
            events = read(dst/'events.csv')
            views = read(dst/'scores.csv')
            subset = [(r['index'],r['clock'],r['channels'],r['all_rays'],r['edge_rays']) for r in views]
            if len(views)!=2*n or (expected and subset!=expected):
                raise ValueError('different query set or supports')
            expected = subset
            for r in events:
                if training_default:
                    # 204 active sites, so the 256 split budget cannot bind.
                    r.update(raw_keep=r['keep'],raw_edit=r['edited'],raw_split=r['split'],
                             raw_drop=r['drop'],split_cap=cap)
                if int(r['tokens'])!=t or int(r['split_cap'])!=cap:
                    raise ValueError('wrong shapes')
                if (min(cap,int(r['raw_split']))!=int(r['split']) or
                        int(r['raw_split'])+int(r['raw_edit'])!=int(r['split'])+int(r['edited'])):
                    raise ValueError('nonconservative split overflow')
                if int(r['index']) and int(r['integrated']):
                    if sum(int(r[k]) for k in ('keep','edited','split','drop'))!=(t-1)//5:
                        raise ValueError('unexplained site count')
                actions.append(dict(seed=11,**r))
            scores.extend(dict(seed=11,split_cap=cap,**r) for r in views)
            for clock in ('arrival','final'):
                rows = [r for r in views if r['clock']==clock]
                def sum_rows(k):
                    return sum(float(r[k]) for r in rows)
                def sum_events(k):
                    return sum(int(r[k]) for r in events)
                row = dict(scene=scene,seed=11,clock=clock,tokens=t,split_cap=cap,
                           sites=(t-1)//5,queries=len(rows),points=sum_rows('points')/len(rows),
                           psnr_db=10*log10(sum_rows('channels')/sum_rows('sse')),
                           l1_hit_cm=100*sum_rows('abs_depth_m')/sum_rows('hit'),
                           **{k:100*sum_rows('all_'+k)/sum_rows('all_rays')
                              for k in ('ok2','ok5','ok10','near','miss')},
                           edge2=100*sum_rows('edge_ok2')/sum_rows('edge_rays'),
                           **{k:sum_events(k) for k in ('raw_split','split','drop','edited','keep')},
                           clipped=sum_events('raw_split')-sum_events('split'))
                table.append(row)
                if clock=='final':
                    print(scene,t,cap,*[round(row[k],4) for k in
                          ('points','raw_split','split','ok2','edge2','psnr_db','near')])
    save(target/'summary.csv',table)
    save(target/'scores.csv',scores)
    save(target/'events.csv',actions)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--target',type=Path,required=True)
    args = p.parse_args()
    summarize(args.baseline,args.source,args.target)
