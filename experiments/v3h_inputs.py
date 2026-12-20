"""Rebuild the private mapping stream with the exact v3f sensor digests."""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from experiments.v3g_extract import run


def writes(rows):
    ids = [int(r['id']) for r in rows if int(r['map'])]
    if ids != [k for k in range(10204) if k%8 in (0,3,6)]:
        raise ValueError('mapping timestamps changed')
    return ids


def encode(i, rgb, dep, K, remap, digest, out):
    import lz4.frame
    x = cv2.remap(np.frombuffer(rgb,np.uint8).reshape(480,640,3),*remap,cv2.INTER_LINEAR)
    z = np.frombuffer(dep,'<u2').reshape(480,640).copy()
    z[(z<300)|(z>8000)] = 0
    packet = x.tobytes()+z.tobytes()
    if hashlib.sha256(packet).hexdigest() != digest:
        raise ValueError(f'wrong color/depth at {i}')
    tmp = out/f'{i}.tmp'
    tmp.write_bytes(lz4.frame.compress(packet))
    tmp.replace(out/str(i))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('bag','sensors','calibration','out'):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    with (a.sensors/'list.csv').open() as f:
        ids = writes(list(csv.DictReader(f)))
    if (a.out/'sealed').exists():
        raise FileExistsError('already sealed')
    n = run(a.bag,a.sensors,a.calibration,a.out,4,mapped=True,process=encode)
    if n!=len(ids) or not all((a.out/str(i)).is_file() for i in ids):
        raise ValueError('incomplete stream')
    (a.out/'sealed').write_text(hashlib.sha256((a.sensors/'list.csv').read_bytes()).hexdigest())
