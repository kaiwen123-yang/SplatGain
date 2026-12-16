"""Independent SplaTAM TUM replay on the sealed sparse RGB-D and pose schedules."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

from experiments.v3_bench import read, save
from experiments.v3_map_seed import queries, setup
from splatgain.v3.metrics import image_scores, perception, pool
from splatgain.v3.tum import pairs, poses, verify_track, role, K
from splatgain.tiled import Tiled


def export(root, track, target):
    packets, _ = pairs(root)
    if track:
        pred = verify_track(packets, read(track))
    else:
        ref = poses(root, [t for t, _, _ in packets])
        pred = {i: np.linalg.solve(ref[packets[0][0]], ref[t])
                for i, (t, _, _) in enumerate(packets) if t in ref and role(i, 40) == 'sensor'}
    dst = target/root.name
    dst.mkdir(parents=True, exist_ok=False)
    for stream in ('rgb', 'depth'):
        (dst/stream).mkdir()
    logs = dict(rgb=[], depth=[], groundtruth=['# T_wc xyzw'])
    ids = []
    for i in range(0, len(packets), 8):
        if role(i, 40) != 'sensor':
            raise RuntimeError('unexpected query')
        if i not in pred:
            continue
        t, d, rec = packets[i]
        data = json.loads(rec)
        for stream, stamp in [('rgb', t), ('depth', d)]:
            fname = stream+f'/{i:06d}.png'
            (dst/fname).symlink_to((root/data[stream]).resolve(strict=True))
            logs[stream].append(f'{stamp:.9f} {fname}')
        T = pred[i]
        logs['groundtruth'].append(' '.join(map(str, (t, *T[:3, 3], *Rotation.from_matrix(T[:3, :3]).as_quat()))))
        ids.append(i)
    for key, lines in logs.items():
        (dst/(key+'.txt')).write_text('\n'.join(lines)+'\n')
    (target/'sensor.yaml').write_text("""dataset_name: 'tum'
camera_params:
  image_height: 480
  image_width: 640
  fx: 525.0
  fy: 525.0
  cx: 319.5
  cy: 239.5
  crop_edge: 0
  png_depth_scale: 5000.0
""")
    (target/'ids.json').write_text(json.dumps(ids))


def score(a):
    from experiments.v3_map_projection import bounded_field
    setup()
    engine = Tiled(a.device)
    lp = perception(a.device)
    packets, _ = pairs(a.root)
    ids = json.loads((a.target/'ids.json').read_text())
    with np.load(a.params, allow_pickle=False) as p:
        if p['cam_trans'].shape[-1] != len(ids) or not np.allclose(p['intrinsics'][:3, :3], K):
            raise ValueError('camera count or grid mismatch')
        trajectory = np.loadtxt(a.target/a.root.name/'groundtruth.txt')
        T = np.repeat(np.eye(4)[None], len(ids), axis=0)
        T[:, :3, 3] = trajectory[:, 1:4]
        T[:, :3, :3] = Rotation.from_quat(trajectory[:, 4:]).as_matrix()
        W = np.repeat(np.eye(4)[None], len(ids), axis=0)
        W[:, :3, 3] = p['cam_trans'][0].T
        W[:, :3, :3] = Rotation.from_quat(p['cam_unnorm_rots'][0].T[:, [1,2,3,0]]).as_matrix()
        delta = float(np.max(np.abs(W @ T-np.eye(4))))
        if delta > 1e-4:
            raise ValueError(f'pose mismatch {delta}')
        N = len(p['means3D'])
        field = dict(ids=np.arange(N), center=p['means3D'],
                     orientation=Rotation.from_quat(p['unnorm_rotations'][:, [1,2,3,0]]).as_matrix(),
                     opacity_logit=p['logit_opacities'].reshape(-1),
                     log_scale=np.broadcast_to(p['log_scales'], (N, 3)).copy(), rgb=p['rgb_colors'])
    rows, summary = [], []
    for method in ('raw', 'bounded'):
        part = []
        for i, q in queries(a.root, packets):
            r = dict(projection=method, index=i, points=N, status='no_reference')
            if q.pose is not None:
                f = field if method == 'raw' else bounded_field(field, q.K, q.pose, q.size)
                im = engine(f, q.K, q.pose, q.size)[0]
                r.update(status='ok', **image_scores(im[..., 5], im[..., :3], q, lp))
            part.append(r)
        summary.append(dict(projection=method, input_frames=len(ids), max_pose_err=delta, **pool(part)))
        rows.extend(part)
    save(a.target/'summary.csv', summary)
    save(a.target/'views.csv', rows)
    print(summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--target', type=Path, required=True)
    p.add_argument('--track', type=Path)
    p.add_argument('--params', type=Path)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    a = p.parse_args()
    if a.params:
        score(a)
    else:
        export(a.root, a.track, a.target)
