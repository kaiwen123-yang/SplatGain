"""Replay or score a sealed v3 map on TUM. Run with PYTHONPATH=src:. ."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from experiments.v3_map_seed import inputs, arrays, queries, low, setup
from experiments.v3_tum_guard import combine
from experiments.s9_report import read
from splatgain.seedmap import SeedMap
from splatgain.tiled import Tiled
from splatgain.v3.tum import pairs, poses, verify_track
from splatgain.v3.metrics import motion_scores, image_scores, pool, perception, timing


def save(path, rows):
    if not rows:
        raise ValueError('empty '+path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix('.tmp')
    with stage.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    stage.replace(path)


def guard_track(a, packets):
    first, kf = read(a.track), read(a.direct)
    left, right = [verify_track(packets, r) for r in (first, kf)]
    # An identical loss mask leaves the same last accepted anchor on both arms.
    # Do not invent a pose for a failed packet or shift the keyframe cadence.
    chain, changes = combine(left, right, {int(r['index']): r['status'] for r in kf if r['T_wc']})
    if changes:
        save(a.out/'links.csv', changes)
    a.track = a.out/'track.csv'
    save(a.track, [dict(r, T_wc=json.dumps(chain[int(r['index'])].tolist(), separators=(',', ':')))
                   if r['T_wc'] else r for r in first])


def build(a, packets):
    m = SeedMap(max_additions=3072)
    steps = []
    for i, f in inputs(a.root, packets, a.track):
        start = perf_counter()
        if f is not None:
            m.update(low(f, f.pose))
        steps.append(dict(index=i, accepted=int(f is not None), points=len(m.counts),
                          fusion_ms=(perf_counter()-start)*1000))
    save(a.out/'writes.csv', steps)
    m.save(a.out/'map.npz')
    return m, dict(writes=len(steps), accepted_writes=sum(s['accepted'] for s in steps),
                   **{'fusion_'+k: v for k, v in timing([s['fusion_ms'] for s in steps if s['accepted']]).items()})


def evaluate(a):
    setup()
    packets, counts = pairs(a.root)
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    if a.direct:
        guard_track(a, packets)
    if a.track:
        rows = read(a.track)
        verify_track(packets, rows)
        reference = poses(a.root, [float(r['rgb_time']) for r in rows])
        scores = motion_scores(rows, reference)
    else:
        scores = {}
    m, run = (SeedMap.load(a.snapshot), {}) if a.snapshot else build(a, packets)
    meta = dict(sequence=a.root.name, arm=a.arm, track='rgbd' if a.track else 'supplied',
                **counts, **scores, **run)
    fields = arrays(m)
    if a.width != 1:
        fields['log_scale'] = fields['log_scale'].copy()
        fields['log_scale'][:, :2] += np.log(a.width)
    render = Tiled(a.device)
    lp = None if a.no_lpips else perception(a.device)
    rows = []
    for i, q in queries(a.root, packets):
        item = dict(sequence=a.root.name, arm=a.arm, index=i, points=len(m.counts),
                    status='missing_reference')
        if q.pose is not None:
            effective = fields
            if a.bounded:
                from experiments.v3_map_projection import bounded_field
                effective = bounded_field(fields, q.K, q.pose, q.size)
            im, _, stat = render(effective, q.K, q.pose, q.size)
            item.update(status='ok', render_ms=stat['total_ms'], raster_bytes=stat['device_bytes'],
                        **image_scores(im[..., 5], im[..., :3], q, lp))
        rows.append(item)
    save(a.out/'views.csv', rows)
    costs = [r['render_ms'] for r in rows if r['status']=='ok']
    if costs:
        meta.update({'render_'+k: v for k, v in timing(costs).items()})
        meta['peak_raster_bytes'] = max(r.get('raster_bytes', 0) for r in rows)
    summary = dict(**meta, **pool(rows))
    save(a.out/'summary.csv', [summary])
    print(summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--track', type=Path)
    p.add_argument('--direct', type=Path, help='fixed keyframe trace for C2 only')
    p.add_argument('--snapshot', type=Path)
    p.add_argument('--width', type=float, default=1.)
    p.add_argument('--arm', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--no-lpips', action='store_true')
    p.add_argument('--bounded', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if (args.direct and not args.track) or not 0 < args.width <= 2:
        p.error('C2 needs adjacent and direct traces, width must be in (0, 2]')
    evaluate(args)
