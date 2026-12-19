"""Recompute every virtual view of the indoor RGB-D run after sealing."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
import cv2
from experiments.v3d_rectify import dense_right


def audit(root, workers):
    cv2.setNumThreads(1)
    raw, stereo = root/'sensors', root/'mav0'
    if (stereo/'gt_trajectory.csv').exists():
        raise ValueError('unexpected external trajectory')
    with (raw/'list.csv').open() as f:
        sensors = list(csv.DictReader(f))
    if [int(r['id']) for r in sensors] != [i for i in range(10204) if i % 8 != 4]:
        raise ValueError('missing or extra timestamp')
    fx = float(np.load(raw/'K.npy')[0,0])
    with (root/'right.csv').open() as f:
        receipts = list(csv.reader(f))

    def check(pair):
        s, r = pair
        k = int(s['id'])
        name = f'{k:05}.png'
        if r[:3] != [s['t'], name, s['map']] or int(s['map']) != int(k % 8 in (0,3,6)):
            raise ValueError('wrong delivery schedule')
        left, depth = raw/'rgb'/name, raw/'depth'/name
        if not (stereo/'cam0/data'/name).samefile(left):
            raise ValueError('left image mismatch')
        for folder, src in [('rgb0',left), ('depth0',depth)]:
            link = stereo/folder/'data'/name
            if link.exists() != bool(int(s['map'])) or (link.exists() and not link.samefile(src)):
                raise ValueError('mapping input mismatch')
        z = cv2.imread(str(depth), -1)
        rgb = cv2.cvtColor(cv2.imread(str(left)), cv2.COLOR_BGR2RGB)
        if sha256(rgb.tobytes()+z.tobytes()).hexdigest() != s['sha']:
            raise ValueError('pixels changed')
        right = dense_right(cv2.imread(str(left),0), z, fx=fx, depth_scale=1000.)
        if (not np.array_equal(right, cv2.imread(str(stereo/'cam1/data'/name),0))
                or sha256(right.tobytes()).hexdigest() != r[3]):
            raise ValueError('non-reproducible virtual image')
        return int(s['map'])

    with ThreadPoolExecutor(workers) as pool:
        flags = list(pool.map(check, zip(sensors, receipts, strict=True)))
    return dict(inputs=len(flags), integration_slots=sum(flags))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    print(audit(a.root, a.workers))
