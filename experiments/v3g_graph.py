"""Long-gap registration stress test. Optimizer has no scoring data."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from splatgain.v3_track_graph import Factor, solve
from experiments.v3g_retrieve import POLICIES, SAMPLING, OFFSETS


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def cloud_poses(rows):
    rows = [r for r in rows if r['version'] == 'final' and r['x_m']]
    ids = np.array([int(r['index']) for r in rows])
    if np.any(np.diff(ids) <= 0) or (ids % 8 == 4).any():
        raise ValueError('need ordered non-query poses')
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:,:3,3] = [[float(r[k+'_m']) for k in 'xyz'] for r in rows]
    poses[:,:3,:3] = Rotation.from_quat([[float(r['q'+k]) for k in 'xyzw']
                                        for r in rows]).as_matrix()
    return ids, poses


def choose(rows, by_id, policy):
    selected, passed, count = {}, set(), 0
    for row in rows:
        if row['policy'] != policy or row['status'] != 'accepted':
            continue
        i, j = int(row['i']), int(row['j'])
        if not (0 <= j < i and i%32 == 0 and j%8 == 0):
            raise ValueError('noncausal or invalid edge')
        if i-j <= 1280:
            continue
        count += 1
        M = np.eye(4)
        M[:3] = np.array([float(row[f't{k}']) for k in range(12)]).reshape(3,4)
        # This is a post-seal compatibility diagnostic, not an online decision.
        e = np.linalg.solve(by_id[i], by_id[j] @ M)
        if (np.linalg.norm(e[:3,3]) <= .45 and
                Rotation.from_matrix(e[:3,:3]).magnitude() <= np.pi/6):
            passed.add(i)
        if i not in selected or int(row['rank']) < selected[i][0]:
            selected[i] = (int(row['rank']), j, M)
    return [(j, i, M) for i, (_, j, M) in sorted(selected.items())], len(passed), count


def warp(ids, base, nodes, updated):
    """Interpolate pose corrections, leaving the first camera fixed."""
    pos = np.searchsorted(ids, nodes)
    if nodes[0] != ids[0] or nodes[-1] != ids[-1] or not np.array_equal(ids[pos], nodes):
        raise ValueError('bad support')
    transforms = updated @ np.linalg.inv(base[pos])
    l = np.clip(np.searchsorted(nodes, ids, side='right')-1, 0, len(nodes)-2)
    a = ((ids-nodes[l])/(nodes[l+1]-nodes[l]))[:,None]
    A, B = transforms[l], transforms[l+1]
    p, q = A@base, B@base
    rel = Rotation.from_matrix(p[:,:3,:3].transpose(0,2,1)@q[:,:3,:3])
    out = p.copy()
    out[:,:3,3] = (1-a)*p[:,:3,3]+a*q[:,:3,3]
    out[:,:3,:3] = p[:,:3,:3]@Rotation.from_rotvec(a*rel.as_rotvec()).as_matrix()
    out[pos] = updated
    return out


def refit(job):
    ids, base, links, mode = job
    if not links:
        return base.copy(), 0, 0
    # Common odometry support every 8 indices. No data-dependent resampling.
    nodes = np.unique(np.r_[ids[ids%8 == 0], ids[-1]])
    loc = {k:i for i,k in enumerate(nodes)}
    init = base[np.searchsorted(ids, nodes)]
    chain = [Factor(k, k+1, np.linalg.solve(init[k], init[k+1]), False)
             for k in range(len(nodes)-1)]
    edges = [Factor(loc[j], loc[i], M, True) for j,i,M in links]
    if mode == 'warm':
        # Deliberately sensitive to false matches. Report alongside cold start.
        start, _ = solve(init, chain+[Factor(e.a,e.b,e.target,False) for e in edges], steps=12)
    elif mode == 'cold':
        start = init
    else:
        raise ValueError(mode)
    final, info = solve(start, chain+edges, steps=12)
    path = warp(ids, base, nodes, np.stack(final))
    return path, info['solved'], info['final_cost']


def corrupt(edges, index):
    """Synthetic outlier after verification, independent of any scoring reference."""
    out = list(edges)
    j, i, T = edges[index]
    bad = T.copy()
    bad[0,3] += 5.
    bad[:3,:3] = Rotation.from_euler('y',20.,degrees=True).as_matrix() @ T[:3,:3]
    out[index] = j, i, bad
    return out


def run(camera, links, out, workers, phases=False, sampling=False, offsets=False):
    ids, base = cloud_poses(read(camera))
    if not np.array_equal(ids[ids%8 == 0], np.arange(0,10204,8)):
        raise ValueError('not the recovered trajectory')
    lookup = dict(zip(ids, base))
    records = read(links)
    meta, jobs = [], []
    policies = [f'phase{k}' for k in range(4)] if phases else POLICIES
    if sampling or offsets:
        policies = SAMPLING if sampling else OFFSETS
    for policy in policies:
        probes = {int(r['i']) for r in records if r['policy']==policy}
        if probes != set(range(0,10204,32)):
            raise ValueError('incomplete retrieval')
        edges, passed, total = choose(records, lookup, policy)
        cases = [(policy, edges)]
        if phases and policy == 'phase0' and len(edges)>1:
            cases += [(f'omission{k+1}', edges[:k]+edges[k+1:]) for k in range(len(edges))]
        if offsets and policy=='offset0' and len(edges)>2:
            cases += [(f'corrupt{k+1}',corrupt(edges,k)) for k in (0,len(edges)//2,len(edges)-1)]
        for label, subset in cases:
            warm_only = phases or sampling or offsets
            for mode in (['none'] if not subset else (['warm'] if warm_only else ['cold','warm'])):
                meta.append(dict(bank=label, fit=mode, probes=len(probes), long_pairs=total,
                                 constraints=len(subset), compatible_probes=passed))
                jobs.append((ids, base, subset, mode))
    out.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        for row, (poses, steps, cost) in zip(meta, pool.map(refit, jobs), strict=True):
            row.update(steps=steps, robust_cost=cost,
                       end_m=np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3]),
                       path_m=np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1).sum())
            np.savez(out/(row['bank']+'_'+row['fit']+'.npz'), ids=ids, poses=poses)
            print(row, flush=True)
    with (out/'frozen.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(meta[0]))
        writer.writeheader()
        writer.writerows(meta)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('camera','links','out'):
        p.add_argument(k, type=Path)
    p.add_argument('--workers', type=int, default=3)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--phases', action='store_true')
    g.add_argument('--sampling', action='store_true')
    g.add_argument('--offsets', action='store_true')
    run(**vars(p.parse_args()))
