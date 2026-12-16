"""Read native RGB and common Tiled geometry only after all external maps are closed."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from experiments.s0_score import RGB, read_ply, to_field, Tiled, file_hash
from splatgain.real.sequence import Frame
from splatgain.v3.tum import pairs, poses, role
from splatgain.v3.metrics import image_scores, pool, perception


def readout(a):
    packets, _ = pairs(a.root)
    truth = poses(a.root, [t for t, _, _ in packets])
    origin = truth[packets[0][0]]
    engine = Tiled(a.device)
    native = RGB(a.bridge)
    lp = perception(a.device) if a.lpips else None
    summaries, rows = [], []
    paths = sorted(a.runs.glob('*.json'))
    names = {path.stem for path in paths}
    if names not in ({'reopen_rgb', 'reopen_dn'}, {'original_rgb', 'original_dn', 'complete_rgb', 'complete_dn'}):
        raise ValueError('incomplete attempt ledger')
    for path in paths:
        receipt = json.loads(path.read_text())
        name = receipt['mode']
        if name != path.stem or receipt['scene'] != a.root.name:
            raise ValueError('wrong receipt')
        if receipt['status'] == 'failed' and a.keep_failures:
            continue
        if receipt['status'] != 'ok':
            raise ValueError('external run incomplete')
        folder = a.runs/name
        ply, = (folder/'gs/merged').glob('iteration_*/point_cloud.ply')
        if file_hash(ply) != receipt['ply']:
            raise ValueError('changed PLY')
        raw = read_ply(ply)
        if len(raw) != receipt['points']:
            raise ValueError('point count')
        native.load(raw)
        field = to_field(raw)
        from scipy.spatial.transform import Rotation
        with (a.runs/'mav0/gt_trajectory.csv').open() as f:
            supplied = list(csv.reader(f))[1:]
        def load(i, pose):
            t, _, line = packets[i]
            rec = json.loads(line)
            rgb = cv2.imread(str(a.root/rec['rgb']))[:, :, ::-1]/255.
            z = cv2.imread(str(a.root/rec['depth']), -1).astype(np.float32)/5000.
            return Frame(str(i), t, np.array(rec['K']), pose, rgb, z)
        parity = []
        for j in (0, len(supplied)//2, len(supplied)-1):
            v = np.array(supplied[j][1:], float)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = Rotation.from_quat(v[3:7]).as_matrix(), v[:3]
            f = load(receipt['ids'][j], T)
            gt = cv2.imread(str(folder/f'gs/rendered_rgb/m{j:05}.png'))
            if gt is not None:
                parity.append(np.abs(native.render(f, T).astype(float)-gt[:, :, ::-1]).mean())
        if len(parity) < 2 or max(parity) > 1:
            raise ValueError(('native RGB parity', name, parity))
        views = []
        for i, (t, _, _) in enumerate(packets):
            if role(i, 40) != 'query':
                continue
            r = dict(mode=name, poses=receipt['poses'], index=i, points=len(raw), status='missing_pose')
            if t in truth:
                q = load(i, np.linalg.solve(origin, truth[t]))
                rgb = native.render(q, q.pose)
                effective = field
                if a.bounded:
                    from experiments.v3_map_projection import bounded_field
                    effective = bounded_field(field, q.K, q.pose, q.size)
                z = engine(effective, q.K, q.pose, q.size)[0][..., 5]
                r.update(status='ok', **image_scores(z, rgb/255., q, lp))
                if a.gallery:
                    d = a.gallery/name
                    d.mkdir(exist_ok=True, parents=True)
                    if not cv2.imwrite(str(d/f'{i}.png'), rgb[:, :, ::-1]):
                        raise OSError('PNG')
            views.append(r)
        rows.extend(views)
        summaries.append(dict(scene=a.root.name, poses=receipt['poses'], mode=name,
                              projection='bounded' if a.bounded else 'raw',
                              sent=len(receipt['ids']), integrated=receipt['integrated'],
                              reload_mae8=max(parity), wall_s=receipt['wall_s'], **pool(views)))
        print(summaries[-1], flush=True)
    if not summaries:
        raise ValueError('all attempts failed')
    for suffix, data in [('summary', summaries), ('views', rows)]:
        prefix = 'bounded_' if a.bounded else ''
        with (a.runs/(prefix+suffix+'.csv')).open('x', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in data for k in r)), lineterminator='\n')
            w.writeheader()
            w.writerows(data)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for field in ('root', 'runs', 'bridge'):
        parser.add_argument('--'+field, type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--gallery', type=Path)
    parser.add_argument('--lpips', action='store_true')
    parser.add_argument('--bounded', action='store_true')
    parser.add_argument('--keep-failures', action='store_true')
    cv2.setNumThreads(1)
    readout(parser.parse_args())
