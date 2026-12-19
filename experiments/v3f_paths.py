"""Post-seal evaluation of two independent trajectories on the indoor capture.

No external reference is an input to query_cameras. Global position comparison
is a separate diagnostic against an estimated reference, never ground truth.
"""
from pathlib import Path
import argparse
import csv
import json
import re
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3d_paths import rigid
from experiments.v3d_track import match
from experiments.v3e_measure import SECTIONS, FRAMES
from experiments.v3e_paired import save, ARMS
from splatgain.v3.trajectory import evaluate


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def rigid_check(trace):
    if not trace:
        raise ValueError('no poses')
    x = np.stack(list(trace.values()))
    if (x.shape != (len(trace), 4, 4) or not np.isfinite(x).all()
            or not np.allclose(x[:, 3, :], [0., 0., 0., 1.], atol=1.e-7, rtol=0)
            or not np.allclose(x[:, :3, :3].transpose(0, 2, 1)@x[:, :3, :3],
                               np.eye(3), atol=1.e-5, rtol=0)
            or (np.linalg.det(x[:, :3, :3]) <= 0).any()):
        raise ValueError('non-rigid pose')


def parse(root, arm, version, stamps):
    out = {}
    duplicates = 0
    if arm == 'go':
        name = ('okvis2-slam_trajectory.csv' if version == 'issued'
                else 'okvis2-slam-final-ba-gs_trajectory.csv')
        ids = sorted(stamps)
        times = [stamps[i] for i in ids]
        with (root/name).open() as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                k = ids[match(times, int(row[0]))]
                if k in out:
                    if version == 'final':
                        raise ValueError('ambiguous final pose')
                    duplicates += 1
                    continue
                data = np.asarray(row[1:8], float)
                if abs(np.linalg.norm(data[3:])-1) > 1.e-4:
                    raise ValueError('non-unit rotation')
                T = np.eye(4)
                T[:3, :3] = Rotation.from_quat(data[3:]).as_matrix()
                T[:3, 3] = data[:3]
                out[k] = T
    elif arm == 'sg':
        source = root/('issued.csv' if version == 'issued' else 'corrected.csv')
        rows = read(source)
        if [(int(r['id']), int(r['ns'])) for r in rows] != list(stamps.items()):
            raise ValueError('wrong sensor order')
        for r in rows:
            if r['T_wc']:
                out[int(r['id'])] = np.asarray(json.loads(r['T_wc']), float)
    else:
        raise ValueError('unknown arm')
    rigid_check(out)
    return out, duplicates


def query_cameras(trace, ns, query=FRAMES):
    """Use only the two bracketing non-query estimates of this very system."""
    result = {}
    for k in query:
        if k in trace:
            raise ValueError('query in sensor stream')
        if k-1 not in trace or k+1 not in trace:
            continue
        dt = int(ns[k+1])-int(ns[k-1])
        if dt <= 0 or dt > 150_000_000 or not ns[k-1] < ns[k] < ns[k+1]:
            continue
        alpha = (int(ns[k])-int(ns[k-1]))/dt
        a, b = trace[k-1], trace[k+1]
        T = np.eye(4)
        rot = Rotation.from_matrix(a[:3,:3].T@b[:3,:3])
        T[:3,:3] = a[:3,:3]@Rotation.from_rotvec(alpha*rot.as_rotvec()).as_matrix()
        T[:3,3] = (1-alpha)*a[:3,3]+alpha*b[:3,3]
        result[k] = T
    return result


def coverage(expected, delivered):
    missing = np.array([k not in delivered for k in expected], dtype=bool)
    n = int(missing.sum())
    start = np.flatnonzero(missing & ~np.r_[False, missing[:-1]])
    stop = np.flatnonzero(missing & ~np.r_[missing[1:], False])+1
    return dict(offered=len(expected), poses=len(expected)-n, missing=n,
                coverage_pct=100*(1-n/len(expected)), missing_runs=len(start),
                longest_missing=int((stop-start).max(initial=0)),
                resumed=int((stop < len(expected)).sum()))


def one_second(ns, keys):
    """Fixed interval relative motion on identical endpoints in both arms."""
    t = np.asarray(ns, dtype=np.int64)[keys]
    ideal = t+1_000_000_000
    hi = np.searchsorted(t, ideal).clip(1, len(t)-1)
    j = hi-(np.abs(t[hi-1]-ideal) <= np.abs(t[hi]-ideal))
    good = np.flatnonzero(np.abs(t[j]-ideal) <= 25_000_000)
    return good, j[good]


def score(trace, reference, keys, ns):
    T = np.stack([trace[k] for k in keys])
    R = reference[keys]
    out = evaluate(T, R)
    i, j = one_second(ns, keys)
    if not len(i):
        raise ValueError('no one-second pairs')
    E = np.linalg.solve(np.linalg.solve(R[i], R[j]), np.linalg.solve(T[i], T[j]))
    angles = Rotation.from_matrix(E[:,:3,:3]).magnitude()
    aligned = rigid(T[:, :3, 3], R[:, :3, 3])
    err = np.linalg.norm(aligned-R[:, :3, 3], axis=1)
    if abs(np.sqrt(np.mean(err**2))-out['ate_rmse_m']) > 1e-7:
        raise ValueError('plot mismatch')
    return dict(common=len(keys), **out, rpe_step_deg=np.degrees(out['rpe_rotation_rmse_rad']),
                pairs_1s=len(i), rpe_1s_m=float(np.sqrt(np.mean(np.sum(E[:,:3,3]**2, axis=1)))),
                rpe_1s_deg=float(np.degrees(np.sqrt(np.mean(angles**2)))),
                path_m=float(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum()),
                end_to_start_m=float(np.linalg.norm(T[-1,:3,3]-T[0,:3,3])),
                aligned_p95_m=float(np.percentile(err, 95))), aligned, err


def run(root, out, times, references):
    if any(json.loads((root/(arm+'Run')/'wall.json').read_text())['return_code'] != 0 for arm in ARMS):
        raise ValueError('need two complete programs')
    sensors = read(root/'sensors/list.csv')
    stamps = {int(r['id']): int(r['t']) for r in sensors}
    if (list(stamps) != [k for k in range(10204) if k%8 != 4] or len(times) != 10204
            or not all(stamps[k] == times[k] for k in stamps)):
        raise ValueError('sensor index mismatch')
    writes = {int(v['t']): int(v['id']) for v in sensors if int(v['map'])}
    if len(writes) != 3827:
        raise ValueError('wrong schedule')
    go = root/'goRun'
    if (root/'mav0/gt_trajectory.csv').exists() or (go/'gt_trajectory.csv').exists():
        raise ValueError('external camera file present')
    log = (go/'run.log').read_text(errors='replace')
    if 'GT pose mapping:' in log:
        raise ValueError('poses supplied to external program')
    exports = [(int(i), int(j)) for i, j in re.findall(r'SG8 RETURN (\d+) (\d+)', log)]
    counts = [(int(i), int(j)) for i, j in re.findall(r'SG8 COUNT (\d+) (\d+)', log)]
    go_times = [i for i, _ in counts]
    if (exports != [(i, i) for i in go_times] or not set(go_times) <= set(writes)
            or sorted(set(go_times)) != go_times or [j for _, j in counts] != list(range(1,len(counts)+1))):
        raise ValueError('unexpected mapping stream')
    final, = read(next(go.glob('*run_summary.csv')))
    if len(counts) != int(final['save_iteration_frames']):
        raise ValueError('export differs from event count')
    issued = read(root/'sgRun/issued.csv')
    mapped = {'sg': {int(r['ns']) for r in issued if int(r['write'])}, 'go': set(go_times)}
    if not mapped['sg'] <= set(writes):
        raise ValueError('unplanned integration')
    traces, summary, events = {}, [], []
    for a in ARMS:
        for ver in ('issued', 'final'):
            trace, dup = parse(root/(a+'Run'), a, ver, stamps)
            traces[a, ver] = trace
            summary.append(dict(arm=a, version=ver, **coverage(stamps, trace),
                                duplicates=dup, scheduled=len(writes), integrated=len(mapped[a])))
        cameras = query_cameras(traces[a,'final'], times)
        x = np.full((len(times),4,4), np.nan)
        for i, pose in cameras.items():
            x[i] = pose
        np.save(out/f'{a}_views.npy', x)
        for k, ns in stamps.items():
            events.append(dict(arm=a, index=k, issued=int(k in traces[a,'issued']),
                               final=int(k in traces[a,'final']), scheduled=int(ns in writes),
                               mapped=int(ns in mapped[a])))
        for row in summary[-2:]:
            row['queries'] = len(cameras)
    save(out/'coverage.csv', summary)
    save(out/'events.csv', events)
    sig = dict(go_warnings=log.count('3d2d tracking lost'), go_drops=log.count('SG8 DROP'),
               sg_loops=sum(r['loop']=='accepted' for r in issued),
               sg_recovery=sum(r['recovery']!='none' for r in issued),
               sg_revisions=sum(int(r['revisions']) for r in issued),
               sg_map_accepted=sum(int(r['map_accepted']) for r in issued),
               common_writes=len(mapped['sg'] & mapped['go']))
    (out/'events.json').write_text(json.dumps(sig))
    keys = sorted(set.intersection(*(set(x) for x in traces.values())))
    summary, segments, paths = [], [], dict(keys=keys)
    for ref, filename in references.items():
        poses = np.load(filename, allow_pickle=False)
        if poses.shape != (len(times),4,4):
            raise ValueError('reference grid mismatch')
        paths[ref] = poses[keys,:3,3]
        for (arm, ver), trace in traces.items():
            measures, aligned, err = score(trace, poses, keys, times)
            summary.append(dict(reference=ref, arm=arm, version=ver, **measures))
            paths[f'{ref}_{arm}_{ver}'] = aligned
            for name, lo, hi in SECTIONS[1:]:
                e = err[(np.array(keys)>=lo)&(np.array(keys)<hi)]
                segments.append(dict(reference=ref, arm=arm, version=ver, part=name, n=len(e),
                                     rms_m=np.sqrt(np.mean(e**2)) if len(e) else ''))
    save(out/'trajectories.csv', summary)
    save(out/'sections.csv', segments)
    np.savez(out/'paths.npz', **paths)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'out', 'times', 'raw', 'loop'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.root, args.out, np.load(args.times, allow_pickle=False), {'raw':args.raw, 'loop':args.loop})
