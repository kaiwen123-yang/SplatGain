"""Paired summaries of the seven motion/map trials and J0-J9. Standard library only."""
from pathlib import Path
import argparse
import csv
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]/'results/v3'
METRICS = ('hit_l1_cm', 'l1_miss1m_cm', 'ok2_pct', 'ok5_pct', 'ok10_pct',
           'near_pct', 'far_pct', 'miss_pct', 'edge2_pct', 'psnr_db', 'ssim', 'lpips_squeeze', 'mean_points')


def read(name):
    with (ROOT/name).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def metric_values(row):
    return {k: float(row[k]) if row.get(k) else '' for k in METRICS}


def match(before, after):
    for key in ('queries', 'scored', 'rays'):
        if int(before[key]) != int(after[key]):
            raise ValueError('unequal denominators')
    return {k+'_delta': float(after[k])-float(before[k]) for k in METRICS if before.get(k) and after.get(k)}


def aggregate():
    rows, macro, contrast = {}, [], []
    for name in ['bench/bounded_mapping.csv', 'coupled/mapping.csv']:
        for r in read(name):
            arm = r['arm'].removesuffix('_bounded')
            scene = r['sequence'].removeprefix('rgbd_dataset_freiburg')
            if scene in rows.setdefault(arm, {}):
                raise ValueError('duplicate system')
            rows[arm][scene] = r
    if any(set(group) != set(rows['C0']) for group in rows.values()) or len(rows['C0']) != 7:
        raise ValueError('incomplete seven-sequence matrix')
    for arm, group in rows.items():
        reference = arm.removesuffix('_D5') if arm.endswith('_D5') else 'C0'
        for s, row in group.items():
            control = rows[reference][s]
            deltas = match(control, row)
            if arm.endswith('_D5') and deltas['mean_points_delta']:
                raise ValueError('unexpected edit count')
            contrast.append(dict(scene=s, arm=arm, baseline=reference, **deltas))
        part = [r for r in contrast if r['arm']==arm]
        macro.append(dict(arm=arm, baseline=reference, n=len(group),
                          **{k: mean(float(r[k]) for r in group.values()) for k in METRICS},
                          **{k+'_wins': sum(r[k+'_delta']*sign > 0 for r in part)
                             for k, sign in [('hit_l1_cm',-1), ('l1_miss1m_cm',-1), ('ok2_pct',1),
                                             ('ok5_pct',1), ('psnr_db',1), ('miss_pct',-1)]}))
    return rows, macro, contrast


def joint():
    arms = []
    base = read('bench/mapping.csv')
    optimized = read('opt/refit_summary.csv')
    for key in ['desk','xyz']:
        scene = '1_'+key
        def branch(code, detail, item, control, training='', seed='', clock='final'):
            match(control, item)
            arms.append(dict(scene=scene, code=code, implementation=detail,
                             training=training, seed=seed, clock=clock, projection='raw',
                             queries=item['queries'], scored=item['scored'], rays=item['rays'],
                             **metric_values(item)))
        def lookup(method):
            item, = [row for row in base if row['sequence'].endswith('freiburg'+scene) and row['arm']==method]
            return item
        x = lookup('C0')
        branch('J0', 'C0 + SeedMap', x, x)
        branch('J1', 'C7 + SeedMap', lookup('C7'), x)
        for code, name in [('J2','adjacent'), ('J3','C7'), ('J4','C6')]:
            item, = [row for row in optimized if row['case']==key+'_'+name and row['branch']=='D5_k32']
            branch(code, ('C0' if name=='adjacent' else name)+' + D5-32', item, x)
        start = item
        for table in ['anchors', 'fr3_anchors']:
            for r in read('learn/'+table+'/'+key+'_terminal_summary.csv'):
                method, _, seed = r['branch'].partition('_')
                if method == 'seed':
                    if any(abs(v)>1e-5 for v in match(start, r).values()):
                        raise ValueError('different pre-edit map')
                    continue
                ident = dict(analytic='J5', adam='Adam-8', lm='LM', mlp='J6',
                             plain='J7', geo='J8')[method]
                branch(ident, 'C6 + D5-32 + '+method, r, start, 'fr3' if seed else '', seed)
        for file in ('delivery', 'live/queue', 'live/drop'):
            for r in read(file+'/summary.csv'):
                if r['scene']==key:
                    branch('J9', 'C0 / '+file+' / '+r['branch'], r, x,
                           'fr3' if r['branch']!='base' else '', '11' if r['branch']!='base' else '',
                           'latest_visible')
    return arms


def paired_support(files):
    data = [r for path in files for r in read(path)]
    summaries = []
    for s in sorted(set(r['scene'] for r in data)):
        rows = [r for r in data if r['scene']==s]
        kept = [r for r in rows if r['status']=='ok']
        def total(key):
            return sum(float(r[key]) for r in kept)
        common = total('common')
        summaries.append(dict(scene=s, attempted=len(rows), scored=len(kept), valid=int(total('rays')),
             common=int(common), common_pct=100*common/total('rays'), lost=int(total('lost')),
             found=int(total('found')), before_l1_cm=100*total('before_l1_m')/common,
             after_l1_cm=100*total('after_l1_m')/common,
             net2_on_common=int(total('after_ok2')-total('before_ok2')),
             net2_from_coverage=int(total('found_ok2')-total('lost_ok2'))))
    return summaries


def main(output):
    _, macro, deltas = aggregate()
    save(output/'macro.csv', macro)
    save(output/'contrasts.csv', deltas)
    save(output/'joint.csv', joint())
    common = paired_support(['coupled/support_'+k+'.csv' for k in ['front','desk','office']])
    if len(common)!=7 or sum(r['attempted'] for r in common)!=305:
        raise ValueError('incomplete common-hit measurement')
    save(output/'common_hits.csv', common)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    main(p.parse_args().output)
