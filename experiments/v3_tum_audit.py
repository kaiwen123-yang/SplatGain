"""TUM sensor-only quality strata and intrinsics interventions, no tuning by reference."""
import argparse
from pathlib import Path
import json

import cv2
import numpy as np

from experiments.v3_bench import read, save, setup
from experiments.v3_tum_track import run
from splatgain.v3 import tum
from splatgain.v3.metrics import motion_scores

from splatgain.v3.datasets import CALIBRATED


def alternate(root, out):
    # No distortion correction or extra scale. Isolate only the matrix.
    fx, fy, cx, cy = CALIBRATED[int(root.name.split('freiburg')[1][0])]
    rows, summary = run(root, 40, calibrated=True)
    save(out/'alt_track.csv', rows)
    save(out/'alt_metrics.csv', [dict(fx=fx, fy=fy, cx=cx, cy=cy, **summary)])


def sensor(root, base, out):
    packets, counts = tum.pairs(root)
    track = read(base)
    supported = tum.verify_track(packets, track)
    reference = tum.poses(root, [float(r['rgb_time']) for r in track])
    rows = []
    for i, (t, d, line) in enumerate(packets):
        data = json.loads(line)
        gray = cv2.imread(str(root/data['rgb']), 0)
        depth = cv2.imread(str(root/data['depth']), -1)
        if gray is None or gray.shape != (480, 640) or depth is None or depth.dtype != np.uint16 or depth.shape != gray.shape:
            raise ValueError(f'invalid RGB-D pair {i}')
        query = tum.role(i, 40) == 'query'
        missing = float((depth == 0).mean())
        blur = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        err = ''
        if i and i in supported and i-1 in supported and t in reference and packets[i-1][0] in reference:
            true_delta = np.linalg.solve(reference[packets[i-1][0]], reference[t])
            pred_delta = np.linalg.solve(supported[i-1], supported[i])
            err = 1000*np.linalg.norm((true_delta-pred_delta)[:3, 3])
        rows.append(dict(index=i, role='query' if query else 'sensor', dt_ms=(d-t)*1000,
                         missing=missing, sharpness=blur, rejected='' if query else int(i not in supported),
                         rpe_mm=err))
    save(out/'audit.csv', rows)
    data = [r for r in rows if r['role']=='sensor']
    summary = []
    for name in ('dt_ms', 'sharpness', 'missing'):
        values = np.asarray([r[name] for r in data])
        if name == 'dt_ms':
            values = abs(values)
        lo, hi = np.quantile(values, [.25, .75])
        for label, selection in [('all', values >= -np.inf), ('lower', values <= lo), ('upper', values >= hi)]:
            sub = [r for r, yes in zip(data, selection) if yes]
            e = [r['rpe_mm'] for r in sub if r['rpe_mm'] != '']
            summary.append(dict(sequence=root.name, **counts, factor=name, group=label,
                                n=len(sub), low=lo, high=hi, mean=values[selection].mean(),
                                lost=sum(r['rejected'] for r in sub), consecutive_refs=len(e),
                                rpe_rmse_mm=np.sqrt(np.square(e).mean()) if e else ''))
    save(out/'strata.csv', summary)
    return motion_scores(track, reference)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--alternate', action='store_true')
    a = p.parse_args()
    setup()
    print(sensor(a.root, a.base, a.output), flush=True)
    if a.alternate:
        alternate(a.root, a.output)
