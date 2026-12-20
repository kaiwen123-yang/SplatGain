"""Rebuild the immutable fr1 inputs. No query images or posterior witnesses."""
from argparse import ArgumentParser
from copy import copy
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.s9_report import read
from experiments.v3h_stream_report import publish
from experiments.v3i_learn_stream import Ledger
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packed, sensor_stream


@torch.no_grad()
def rebuild(root, scene, output):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    track = root/'tracks'/f'1_{scene}.csv'
    sha = sha256(track.read_bytes()).hexdigest()
    ref, = read(root/'v3h_maps'/f'1_{scene}'/'seed'/'sealed.csv')
    dev = torch.load(root/'dev.pt', weights_only=True, map_location='cpu')
    saved = torch.load(root/'sources'/f'{scene}.pt', weights_only=True, map_location='cpu')
    if (ref['track_sha'] != sha or len(saved) != {'desk': 14, 'xyz': 19}[scene]
            or set(saved) != {j for s, j in dev if s == scene}):
        raise ValueError('unexpected trajectory or input list')
    folder = output/scene
    folder.mkdir(parents=True, exist_ok=True)
    model = SeedMap(max_additions=3072)
    ledger = Ledger()
    rows = []
    old = None
    for i, frame in sensor_stream(root/'data', '1_'+scene, track, train=False):
        if frame is None:
            raise ValueError('reference trajectory is incomplete')
        before = copy(model)
        model.update(frame)
        ids = np.arange(len(model.counts))
        matches = np.flatnonzero(model.counts[:len(before.counts)] != before.counts)
        ledger.record(before, model, matches, ids, len(ids))
        if i in saved:
            record = dev[scene, i]
            x, src = record['sensor'], saved[i]
            ix = x['ids']
            active = src['count'] > 1
            digest = sha256(ix.numpy().tobytes()).hexdigest()
            if (i % 40 != 32 or digest != record['identity'] or model.fingerprint != record['prefix']
                    or not torch.equal(ix, src['ids']) or not torch.equal(packed(model.field)[ix], x['p'])
                    or not torch.equal(torch.from_numpy(model.counts)[ix], src['count'])
                    or not torch.equal(ledger.active[ix], active)
                    or not torch.equal(ledger.store[ix[active], :6], src['prior'][active])
                    or (src['last'] > i).any() or not torch.equal(src['last'] >= 0, active)
                    or not np.allclose(x['cur']['T'].numpy(), frame.pose)
                    or not np.allclose(x['old']['T'].numpy(), old.pose)):
                raise ValueError(f'inconsistent source map at {scene}/{i}')
            path = folder/f'map_{i}.npz'
            if not path.exists():
                tmp = path.with_suffix('.tmp')
                model.save(tmp)
                tmp.replace(path)
            if SeedMap.load(path).fingerprint != record['prefix']:
                raise ValueError('stale replay')
            rows.append(dict(scene=scene, index=i, sites=len(ix), reversible=int(active.sum()),
                             total=len(ids), track_sha=sha, input_sha=record['prefix'], ids_sha=digest))
        old = frame
    if len(rows) != len(saved) or model.fingerprint != ref['output_sha']:
        raise ValueError('terminal reference mismatch')
    publish(folder, 'manifest', rows)
    print(scene, len(rows), sum(r['reversible'] for r in rows), 'prefixes verified')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--output', type=Path, default=Path('frozen'))
    p.add_argument('--scene', choices=('desk', 'xyz'), required=True)
    args = p.parse_args()
    rebuild(args.root, args.scene, args.output)
