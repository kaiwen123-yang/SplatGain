"""Offline anchor revision transport on frozen v3d trajectories. CPU only."""
import argparse
import csv
from pathlib import Path

import numpy as np
from splatgain.v3.trajectory import evaluate, _steps


def transport(ids, ns, issued, final, mode):
    """Re-express ordinary poses in the corrected neighboring anchor frames.

    Blend positions in world coordinates and project a weighted rotation onto
    SO(3). No extrapolation across the end of a trace or a missing anchor.
    """
    if mode not in ('left', 'blend'):
        raise ValueError(mode)
    if not (len(ids) == len(ns) == len(issued) == len(final)
            and np.all(np.diff(ids)>0) and np.all(np.diff(ns)>0)):
        raise ValueError('unordered or unequal traces')
    a = np.flatnonzero(ids % 8 == 0)
    other = np.flatnonzero(ids % 8 != 0)
    if not np.allclose(final[other], issued[other], atol=1e-9, rtol=0):
        raise ValueError('unexpected revision outside anchors')
    out = final.copy()
    if len(a)<2:
        return out
    ix = np.searchsorted(a, other)
    mask = (ix>0)&(ix<len(a))
    idx, ix = other[mask], ix[mask]
    l, r = a[ix-1], a[ix]
    good = ids[r]-ids[l] == 8
    idx, l, r = idx[good], l[good], r[good]
    if not len(idx):
        return out
    def move(k):
        return final[k] @ np.linalg.solve(issued[k], issued[idx])
    left = move(l)
    if mode == 'left':
        out[idx] = left
    else:
        u = ((ns[idx]-ns[l])/(ns[r]-ns[l]))[:, None, None]
        mixed = (1-u)*left+u*move(r)
        U, s, V = np.linalg.svd(mixed[:, :3, :3])
        if s.min() < 1.e-7 or (np.linalg.det(U@V) <= 0).any():
            raise ValueError('ambiguous interpolation')
        mixed[:, :3, :3] = U@V
        out[idx] = mixed
    return out


def run(src, scene, output):
    with np.load(src, allow_pickle=False) as z:
        ids, ns, issued, final = [z[scene+'_'+k] for k in ('ids', 'ns', 'issued', 'final')]
        arms = dict(issued=issued, historical=final)
        for mode in ('left', 'blend'):
            arms[mode] = transport(ids, ns, issued, final, mode)
        valid, truth = z[scene+'_mask'], z[scene+'_truth']
    matched = ids[valid]
    touch = (matched[1:]%8 == 0)|(matched[:-1]%8 == 0)
    def steps(p):
        return _steps(p[:,:3,:3], p[:,:3,3])[1]
    rows = []
    for name, poses in arms.items():
        if name != 'issued' and not np.array_equal(poses[ids%8==0], final[ids%8==0]):
            raise ValueError('anchor changed')
        p = poses[valid]
        m = evaluate(p, truth)
        d = np.linalg.norm(steps(p)-steps(truth), axis=1)*1000
        def rms(a):
            return np.sqrt((a*a).mean())
        rows.append(dict(scene=scene, method=name, common=len(p), incident=int(touch.sum()),
                         ate_cm=m['ate_rmse_m']*100, rpe_mm=rms(d),
                         rot_deg=np.rad2deg(m['rpe_rotation_rmse_rad']),
                         anchor_step_mm=rms(d[touch]), ordinary_step_mm=rms(d[~touch]),
                         changed=int((np.abs(poses-final).max((1,2))>1.e-9).sum())))
    with output.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('scene')
    p.add_argument('output', type=Path)
    run(**vars(p.parse_args()))
