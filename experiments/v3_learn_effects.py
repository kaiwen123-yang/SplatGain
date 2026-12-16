"""Summarize single edits and their two-factor decomposition on frozen prefixes."""
from argparse import ArgumentParser
from math import log10
from pathlib import Path

from experiments.s9_report import read,save


def compute(source,target):
    reports,detail,table = [],[],[]
    for scene,n in [('desk',14),('xyz',19)]:
        data = read(source/scene/'scores.csv')
        save(target/f'{scene}_scores.csv',data)
        variants = sorted({r['arm'] for r in data})
        grid = {(r['arm'],int(r['query'])):r for r in data}
        if len(grid)!=len(data) or len(grid)!=n*len(variants):
            raise ValueError('incomplete frozen response matrix')
        q = list(range(39,40*n,40))
        for t in q:
            matching = {tuple(grid[arm,t][k] for k in ('input_sha','proposal_sha',
                        'sites','all_rays','edge_rays','channels')) for arm in variants}
            if len(matching)!=1:
                raise ValueError('source or denominator drift')
        for arm in variants:
            rows = [grid[arm,t] for t in q]
            def total(k):
                return sum(float(r[k]) for r in rows)
            def ref(k):
                return sum(float(grid['seed',t][k]) for t in q)
            def diff(k):
                return int(total(k)-ref(k))
            if diff('all_ok2')!=total('repairs2')-total('harms2'):
                raise ValueError('2 cm repair conservation')
            if diff('all_near')!=total('made_near')-total('removed_near'):
                raise ValueError('near repair conservation')
            scores = dict(scene=scene,arm=arm,queries=n,rays=int(total('all_rays')),
                          sites=int(total('sites')),wins2=sum(int(r['all_ok2'])>
                          int(grid['seed',t]['all_ok2']) for t,r in zip(q,rows,strict=True)),
                          ok2_delta=diff('all_ok2'),ok5_delta=diff('all_ok5'),
                          ok10_delta=diff('all_ok10'),near_delta=diff('all_near'),
                          miss_delta=diff('all_miss'),edge2_delta=diff('edge_ok2'),
                          psnr_delta_db=10*log10(ref('sse')/total('sse')),
                          **{k:int(total(k)) for k in ('repairs2','harms2','made_near',
                              'removed_near','keep','edited','drop','split','rejected_birth')})
            reports.append(scores)
        for seed in (11,29,47):
            arm = f'geo_{seed}'
            for t in q:
                def d(suffix):
                    return int(grid[arm+suffix,t]['all_ok2'])-int(grid['seed',t]['all_ok2'])
                full,continuity,structure = d(''),d('__continuous'),d('__structure')
                detail.append(dict(scene=scene,seed=seed,query=t,full=full,
                                   continuous=continuity,structure=structure,
                                   interaction=full-continuity-structure,
                                   camera_conditional=full-d('__no_pose'),
                                   verified=d('__verified')))
        for seed in (11,29,47):
            group = [r for r in detail if r['scene']==scene and r['seed']==seed]
            table.append(dict(scene=scene,seed=seed,**{k:sum(r[k] for r in group)
                              for k in ('full','continuous','structure','interaction',
                                        'camera_conditional','verified')}))
    save(target/'summary.csv',reports)
    save(target/'effects.csv',detail)
    save(target/'effects_by_seed.csv',table)
    for row in table:
        print(row)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--target',type=Path,required=True)
    args = p.parse_args()
    compute(args.source,args.target)
