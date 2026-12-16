"""Collect completed arms and record missing outputs without changing denominators."""
import argparse
from pathlib import Path


from experiments.v3_bench import read, save
from splatgain.v3.tum import pairs, poses
from splatgain.v3.metrics import motion_scores


def collect(tum, folders, output, scenes, base):
    master, views, motion, failure, manifest = [], [], [], [], []
    for s in scenes:
        root = tum/('rgbd_dataset_freiburg'+s)
        key = s[2:] if s in ['1_desk', '1_xyz'] else s
        if not (root/'rgb.txt').exists():
            failure.append(dict(scene=s, arm='all', cause='missing_sequence'))
            continue
        packets, counts = pairs(root)
        ids = list(range(39, len(packets), 40))
        archive = root.with_suffix('.tgz')
        manifest.append(dict(scene=s, **counts, queries=len(ids),
                             group=s[0], use='development' if s[0]=='1' else 'training',
                             archive_bytes=archive.stat().st_size if archive.exists() else '',
                             sha256=root.with_suffix('.sha256').read_text().split()[0]
                             if root.with_suffix('.sha256').exists() else ''))
        for code, name in [('full', '0'), ('holdout', '40'), ('holdout_kf', 'kf')]:
            path = base/f'{key}_{name}/track.csv'
            if not path.exists():
                failure.append(dict(scene=s, arm=code, cause='missing_trajectory'))
                continue
            rows = read(path)
            times = [float(r['rgb_time']) for r in rows]
            if times != [t for i, (t, _, _) in enumerate(packets) if name == '0' or i not in ids]:
                raise ValueError('incorrect trajectory support')
            motion.append(dict(scene=s, arm=code, **motion_scores(rows, poses(root, times))))
            for row in rows:
                if not row['T_wc']:
                    failure.append(dict(scene=s, arm=code, cause=row['status'], index=row['index']))
        ref = None
        seen = set()
        for folder in folders:
            for d in sorted(folder.glob(s+'_*')):
                if not (d/'summary.csv').exists():
                    failure.append(dict(scene=s, arm=d.name[len(s)+1:], cause='incomplete_attempt'))
                    continue
                record, = read(d/'summary.csv')
                if record['sequence'] != root.name or record['arm'] in seen:
                    raise ValueError(f'inconsistent or duplicate {s} {d.name}')
                seen.add(record['arm'])
                rows = read(d/'views.csv')
                if [int(r['index']) for r in rows] != ids:
                    raise ValueError('changed query set')
                support = [(r['index'], r['status'], r.get('valid'), r.get('channels')) for r in rows]
                if ref is None:
                    ref = support
                if support != ref:
                    raise ValueError('changed evaluation support')
                for r in rows:
                    if r['status'] != 'ok':
                        failure.append(dict(scene=s, arm=r['arm'], cause=r['status'], index=r['index']))
                master.append(record)
                views.extend(rows)
        for arm in ['supplied', 'C0', 'C1', 'C2']:
            if arm not in seen:
                failure.append(dict(scene=s, arm=arm, cause='missing_system'))
    for name, rows in [('mapping', master), ('queries', views), ('trajectories', motion),
                       ('failures', failure), ('inputs', manifest)]:
        if rows:
            save(output/(name+'.csv'), rows)
    print(len(manifest), len(motion), len(master), len(views), len(failure))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', type=Path, required=True)
    p.add_argument('--base', type=Path, default=Path('work/base'))
    p.add_argument('--folders', type=Path, nargs='+', default=[Path('work/bench')])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scenes', nargs='+', required=True)
    a = p.parse_args()
    collect(a.tum, a.folders, a.output, a.scenes, a.base)
