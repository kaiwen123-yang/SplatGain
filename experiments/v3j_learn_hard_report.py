"""Verify old v3i results independently and summarize equal-count v3j edits."""
from argparse import ArgumentParser
import math
from pathlib import Path
from statistics import mean

from experiments.v3h_stream_report import publish, read
from experiments.v3i_learn_hard_report import summary


FIXED = ('direct', 'direct_no_undo', 'consensus', 'expand')
LEARNED = ('joint', 'disable_exchange', 'disable_undo', 'independent', 'plain',
           'mlp', 'myopic', 'no_witness', 'v3i')
SEEDS = (11, 29, 47)
CELLS = [(arm, seed) for arm in FIXED+LEARNED for seed in (SEEDS if arm in LEARNED else [0])]
FREQUENCIES = ('revoke', 'narrow', 'broaden', 'refit')


EXPLORATORY = ('distribution','dist_mlp','dist_plain','distribution_raw','dist_plain_raw',
               'dist_mlp_raw','dist_no_undo','dist_off','v3i')


def verify(rows, old, scene, i, mm, cells=CELLS):
    expected = set(cells)
    if len(rows) != len(expected) or {(r['arm'],int(r['seed'])) for r in rows} != expected:
        raise ValueError('incomplete or duplicate branch')
    ref = None
    for r in rows:
        if (r['scene'] != scene or int(r['index']) != i or int(r['magnitude_mm']) != mm or i%40 != 32
                or any(not math.isfinite(float(v)) for k,v in r.items() if k not in ('scene','arm'))
                or not 0 <= int(r['ok10']) <= int(r['hits']) <= int(r['rays'])
                or int(r['rays']) != int(r['base_rays'])
                or sum(int(r[k]) for k in ('keep','edited','drop','split')) != 204):
            raise ValueError('inconsistent fixed prefix')
        stats = tuple(r[k] for k in ('valid','rays','base_hits','base_ok10','base_z_abs_m','base_rgb_sse'))
        if ref is not None and stats != ref:
            raise ValueError('different baseline or support')
        ref = stats
        if r['arm']=='v3i':
            prior = old[(i, mm, int(r['seed']))]
            for k in ('keep','edited','drop','split','revoke','valid','gain_sum','harm','repair',
                      'rays','hits','z_abs_m','rgb_sse','base_hits','base_z_abs_m','base_rgb_sse'):
                if abs(float(prior[k])-float(r[k]))>1.e-7:
                    raise ValueError(f'v3i result changed: {scene}/{i}/{mm}/{k}')
        elif (int(r['edited']) != 64 or int(r['drop']) or int(r['split'])
              or sum(int(r[k]) for k in FREQUENCIES) != 64 or r['revoke'] != r['restore']
              or (r['arm'] in ('disable_undo','direct_no_undo','dist_no_undo') and int(r['revoke']))
              or (r['arm']=='expand' and int(r['broaden']) != 64)
              or (r['arm']=='direct' and int(r['changed_vs_direct']))
              or (r['arm'] in ('joint','distribution') and int(r['changed_vs_joint']))):
            raise ValueError('wrong budget, mask or control')


def report(shards, previous, out, exploratory=False):
    labels, arms = CELLS, FIXED+LEARNED
    if exploratory:
        arms = ('direct',)+EXPLORATORY
        labels = [('direct',0)]+[(arm,seed) for arm in EXPLORATORY for seed in SEEDS]
        shards /= 'exploratory'
        original = {(r['scene'],r['index'],r['magnitude_mm']):r
                    for r in read(out/'hard_detail.csv') if r['arm']=='direct'}
        out /= 'exploratory'
    scenarios = {'desk':14, 'xyz':19}
    detail, cells = [], []
    for scene, count in scenarios.items():
        old = {(int(r['index']), int(r['magnitude_mm']), int(r['seed'])):r
               for r in read(previous/f'{scene}.csv') if r['arm']=='joint'}
        indices = sorted({i for i,_,_ in old})
        if len(indices)!=count or len(old)!=count*9:
            raise ValueError('not the original v3i split')
        for mm in (0,15,40):
            group = []
            for i in indices:
                rows = read(shards/scene/f'{i}_{mm}.csv')
                verify(rows, old, scene, i, mm, labels)
                if exploratory:
                    direct, = [r for r in rows if r['arm']=='direct']
                    if direct != original[scene,str(i),str(mm)]:
                        raise ValueError('direct action or evaluation changed')
                group.extend(rows)
            detail.extend(group)
            for arm, seed in labels:
                subset = [r for r in group if r['arm']==arm and int(r['seed'])==seed]
                def total(k):
                    return sum(int(r[k]) for r in subset)
                metrics = summary(subset, scene, mm, arm, seed)
                metrics.update(ok10_pct=100*total('ok10')/total('rays'),
                               base_ok10_pct=100*total('base_ok10')/total('rays'),
                               edits=total('edited')+total('drop')+total('split'))
                for name in ('narrow','broaden','refit','changed_vs_direct','changed_vs_joint'):
                    metrics[name] = '' if (arm=='v3i' or (name=='changed_vs_joint' and not seed)) else total(name)
                cells.append(metrics)
    macro = []
    for mm in (0,15,40):
        for arm in arms:
            group = [r for r in cells if r['arm']==arm and r['magnitude_mm']==mm]
            stats = dict(magnitude_mm=mm, arm=arm, seeds=len(group)//2)
            for k in list(group[0])[4:]:
                reduce = sum if k in ('windows','valid','rays','edits',*FREQUENCIES,'changed_vs_direct',
                                      'changed_vs_joint') else mean
                stats[k] = '' if group[0][k]=='' else reduce(r[k] for r in group)
            macro.append(stats)
    out.mkdir(exist_ok=True, parents=True)
    publish(out, 'hard_detail', detail)
    publish(out, 'hard_cells', cells)
    publish(out, 'hard_macro', macro)
    print('verified', len(detail), 'windows including', len(scenarios), 'development scenes')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--shards', type=Path, default=Path('hard'))
    p.add_argument('--previous', type=Path, default=Path('results/v3i/learn'))
    p.add_argument('--out', type=Path, default=Path('results/v3j/learn'))
    p.add_argument('--exploratory', action='store_true')
    a = p.parse_args()
    report(a.shards, a.previous, a.out, a.exploratory)
