"""Recompute only v3f sensor anchor features from MCAP, with manifest checks.

Local private material. No poses, query frames, RGB or depth are exported.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import struct
from zipfile import ZipFile

import cv2
import numpy as np


def extract_one(i, rgb, dep, K, remap, digest, out):
    from splatgain.odometry import Observation
    from splatgain.v3_track_pair import extract

    x = cv2.remap(np.frombuffer(rgb, np.uint8).reshape(480, 640, 3),
                  *remap, cv2.INTER_LINEAR)
    z = np.frombuffer(dep, '<u2').reshape(480, 640).copy()
    z[(z < 300) | (z > 8000)] = 0
    if hashlib.sha256(x.tobytes()+z.tobytes()).hexdigest() != digest:
        raise ValueError(f'RGB-D mismatch at {i}')
    obs = Observation.from_rgbd(float(i), K, x.astype('f')/255., z.astype('f')*.001)
    f = extract(obs)
    # Bounded first-stage appearance descriptor. Only older frames are scored.
    tiny = cv2.resize(obs.gray, (32, 24), interpolation=cv2.INTER_AREA).astype('f')
    tiny -= tiny.mean()
    tiny /= max(float(np.linalg.norm(tiny)), 1.)
    values = dict(index=i, thumb=tiny, digest=digest, K=K)
    if f is not None:
        desc = f.descriptors.astype('u1')
        if not np.array_equal(desc, f.descriptors):
            raise ValueError('lossy SIFT cast')
        values.update(image=f.image, points=f.points, desc=desc, orb=f.orb)
    tmp = out/f'{i}.tmp.npz'
    np.savez(tmp, **values)
    tmp.replace(out/f'{i}.npz')


def run(bag, sensors, calibration, out, workers, *, mapped=False, process=extract_one):
    from mcap.reader import NonSeekingReader
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    with (sensors/'list.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(r['id']) for r in rows] != [i for i in range(10204) if i % 8 != 4]:
        raise ValueError('wrong sensor manifest')
    K = np.load(sensors/'K.npy')
    info = json.loads(calibration.read_text())['cam']['/camera/color/camera_info']
    if not np.array_equal(K, np.reshape(info[0], (3, 3))):
        raise ValueError('calibration changed')
    remap = cv2.initUndistortRectifyMap(K, np.array(info[1]), None, K, (640, 480), cv2.CV_16SC2)
    wanted = {}
    for row in rows:
        i = int(row['id'])
        if i % 8 not in ((0,3,6) if mapped else (0,)):
            continue
        if not mapped and (out/f'{i}.npz').exists():
            with np.load(out/f'{i}.npz') as f:
                if str(f['digest']) != row['sha'] or int(f['index']) != i:
                    raise ValueError('stale cache')
            continue
        for topic, key in [('color', 't'), ('depth', 'd')]:
            wanted[topic, int(row[key])] = i, row['sha']
    incomplete, pending, n = {}, [], 0
    with ThreadPoolExecutor(workers) as pool, ZipFile(bag) as archive:
        for name in sorted(x for x in archive.namelist() if x.endswith('.mcap')):
            if not wanted:
                break
            with archive.open(name) as stream:
                reader = NonSeekingReader(stream, validate_crcs=True)
                for _, channel, msg in reader.iter_messages(log_time_order=False):
                    if channel.topic not in ('/camera/color/image_raw', '/camera/depth/image_raw'):
                        continue
                    topic = channel.topic.split('/')[2]
                    sec, ns = struct.unpack_from('<II', msg.data, 4)
                    key = topic, sec*10**9+ns
                    if key not in wanted:
                        continue
                    i, sha = wanted.pop(key)
                    buf = incomplete.setdefault(i, {})
                    buf[topic] = msg.data[72:]
                    if len(buf) == 2:
                        pending.append(pool.submit(process, i, buf['color'], buf['depth'],
                                                   K, remap, sha, out))
                        del incomplete[i]
                        n += 1
                        if len(pending) >= workers*3:
                            pending.pop(0).result()
                        if n % 200 == 0:
                            print('paired', n, flush=True)
    for job in pending:
        job.result()
    if wanted or incomplete:
        raise ValueError('incomplete MCAP extraction')
    print('verified', 'mapping' if mapped else 'anchors', 'new', n)
    return n


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('bag', 'sensors', 'calibration', 'out'):
        p.add_argument(key, type=Path)
    p.add_argument('--workers', type=int, default=4)
    run(**vars(p.parse_args()))
