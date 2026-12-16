"""Sensor/score interfaces for TUM PNG and NICE-SLAM's rendered Replica.

Times for Replica are integer frame ordinals. Never interpret them as a physical
capture rate or use them for power or deadline comparisons.
"""
import json
from pathlib import Path
import numpy as np
from . import tum

REPLICA_K = np.array([[600., 0., 599.5], [0., 600., 339.5], [0., 0., 1.]])
CALIBRATED = {1: (517.3, 516.5, 318.6, 255.3), 2: (520.9, 521.0, 325.1, 249.7),
              3: (535.4, 539.2, 320.1, 247.6)}


def calibration(root):
    fx, fy, cx, cy = CALIBRATED[int(root.name.split('freiburg')[1][0])]
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def pairs(root, *, calibrated=False):
    root = Path(root)
    if (root/'rgb.txt').is_file():
        packets, counts = tum.pairs(root)
        if calibrated:
            grid = calibration(root).tolist()
            packets = [(t, d, json.dumps(dict(json.loads(line), K=grid))) for t, d, line in packets]
        return packets, counts
    if calibrated:
        raise ValueError('TUM sensor matrix only')
    return replica_pairs(root)


def replica_pairs(root):
    color = sorted((root/'results').glob('frame*.jpg'))
    depth = sorted((root/'results').glob('depth*.png'))
    if not color or len(color) != len(depth):
        raise ValueError('incomplete Replica data')
    result = []
    for i, (c, d) in enumerate(zip(color, depth, strict=True)):
        if c.name != f'frame{i:06d}.jpg' or d.name != f'depth{i:06d}.png':
            raise ValueError('nonconsecutive Replica ordinals')
        if any(not p.resolve().is_relative_to(root.resolve()) for p in (c, d)):
            raise ValueError('unexpected data link')
        record = dict(id=str(i), timestamp=float(i), rgb=c.relative_to(root).as_posix(),
                      depth=d.relative_to(root).as_posix(), depth_scale=6553.5, K=REPLICA_K.tolist())
        result.append((float(i), float(i), json.dumps(record)))
    return result, dict(rgb=len(color), depth=len(depth), pairs=len(result), max_offset_ms='')


def poses(root, times):
    root = Path(root)
    if (root/'rgb.txt').is_file():
        return tum.poses(root, times)
    raw = np.loadtxt(root/'traj.txt', ndmin=2)
    if raw.shape != (len(list((root/'results').glob('frame*.jpg'))), 16):
        raise ValueError('trajectory length or format')
    mats = raw.reshape(-1, 4, 4)
    if not np.isfinite(mats).all() or not np.allclose(mats[:, 3, :], [0., 0., 0., 1.]):
        raise ValueError('invalid camera matrix')
    result = {}
    for t in times:
        if not 0 <= t < len(mats) or int(t) != t:
            raise ValueError('frame ordinal')
        result[t] = mats[int(t)]
    return result
