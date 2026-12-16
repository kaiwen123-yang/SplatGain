"""Audit native SplaTAM outputs against SE(3)-aligned T_wc camera centres."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3_bench import read, save
from splatgain.v3.trajectory import evaluate
from splatgain.v3.tum import pairs, poses


def camera_errors(pred, truth):
    # Align with no scale. This diagnostic returns both aggregation choices.
    x = pred[:, :3, 3] - pred[:, :3, 3].mean(0)
    y = truth[:, :3, 3] - truth[:, :3, 3].mean(0)
    u, _, vt = np.linalg.svd(x.T @ y)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    e = np.linalg.norm(x @ (u @ vt) - y, axis=1)
    return float(e.mean()), float(np.sqrt(np.mean(e*e)))


def upstream_indices(root):
    # Independently reproduce the released TUM loader's nearest neighbours and spacing.
    rgb = np.loadtxt(root/'rgb.txt', usecols=[0])
    depth = np.loadtxt(root/'depth.txt', usecols=[0])
    gt = np.loadtxt(root/'groundtruth.txt')
    selected = []
    for t in rgb:
        j = abs(depth-t).argmin()
        k = abs(gt[:, 0]-t).argmin()
        if max(abs(depth[j]-t), abs(gt[k, 0]-t)) >= .08:
            continue
        if selected and t-selected[-1][0] <= 1/32:
            continue
        selected.append((t, depth[j], k))
    T = np.repeat(np.eye(4)[None], len(selected), axis=0)
    r = gt[[k for _, _, k in selected]]
    T[:, :3, :3] = Rotation.from_quat(r[:, 4:]).as_matrix()
    T[:, :3, 3] = r[:, 1:4]
    return selected, np.linalg.inv(T[0]) @ T


def run(a):
    selection, official_truth = upstream_indices(a.root)
    with np.load(a.source/'params.npz', allow_pickle=False) as p:
        n = len(selection)
        W = np.repeat(np.eye(4)[None], n, axis=0)
        W[:, :3, 3] = p['cam_trans'][0].T
        W[:, :3, :3] = Rotation.from_quat(p['cam_unnorm_rots'][0].T[:, [1,2,3,0]]).as_matrix()
        W[0] = p['w2c']
        ref = p['gt_w2c_all_frames'].astype(float)
        discrepancy = float(np.max(abs(ref @ official_truth - np.eye(4))))
        if discrepancy > 1e-4:
            raise ValueError('upstream association differs')
        N = len(p['means3D'])
    pred = np.linalg.inv(W)
    mean_w2c, _ = camera_errors(W, ref)
    metrics = np.column_stack([np.loadtxt(a.source/'eval'/(k+'.txt'), ndmin=1)
                               for k in ('psnr', 'ssim', 'lpips', 'l1', 'rmse')])
    ids = [i for i in range(n) if i == 0 or (i+1)%500 == 0]
    if len(ids) != len(metrics):
        raise ValueError('unexpected upstream evaluation spacing')
    save(a.output/'native_views.csv',
         [dict(index=i, masked_psnr_db=v[0], masked_ms_ssim=v[1], masked_lpips_alex=v[2],
               depth_l1_m=v[3], reported_rmse_m=v[4]) for i, v in zip(ids, metrics, strict=True)])
    save(a.output/'native_summary.csv', [dict(accepted=n, gaussians=N, gt_check=discrepancy,
         scored=len(ids), w2c_mean_m=mean_w2c, masked_psnr_db=metrics[:, 0].mean(),
         masked_ms_ssim=metrics[:, 1].mean(), masked_lpips_alex=metrics[:, 2].mean(),
         depth_l1_m=metrics[:,3].mean(), **evaluate(pred, official_truth))])
    active = {(t, d): pose for (t, d, _), pose in zip(selection, pred, strict=True)}
    logs = read(a.base)
    trace = {(float(r['rgb_time']), float(r['depth_time'])): np.asarray(json.loads(r['T_wc']))
             for r in logs if r['T_wc']}
    packets, _ = pairs(a.root)
    if [(t,d) for t,d,_ in packets] != [(float(r['rgb_time']), float(r['depth_time'])) for r in logs]:
        raise ValueError('expected complete C0 trajectory, no holdout')
    ref = poses(a.root, [t for t, _, _ in packets])
    common = [(t,d) for t,d,_ in packets if (t,d) in trace and (t,d) in active and t in ref]
    rows = []
    for name, source in [('C0', trace), ('SplaTAM', active)]:
        scores = evaluate([source[k] for k in common], [ref[t] for t,_ in common])
        rows.append(dict(system=name, accepted=len(source), same_input_pairs=len(common), **scores))
    save(a.output/'common_motion.csv', rows)
    print(n, len(common), mean_w2c, discrepancy, rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for option in ('root','source','base','output'):
        parser.add_argument('--'+option, type=Path, required=True)
    run(parser.parse_args())
