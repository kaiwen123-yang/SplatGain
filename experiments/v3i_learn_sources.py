"""Replay sensor-only running means. Save previous center/RGB before the last real match."""
from argparse import ArgumentParser
from copy import copy
import csv
from hashlib import sha256
from pathlib import Path

import torch

from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import TRAIN, packed, sensor_stream, visibility


def replay(a):
    torch.set_num_threads(1)
    train = a.scene in TRAIN
    scene = a.scene if train else '1_'+a.scene
    folder = (a.cache if train else a.frozen)/a.scene
    with (folder/('checked.csv' if train else 'manifest.csv')).open() as f:
        rows = {int(r['index']):r for r in csv.DictReader(f)}
    if len(rows) != (96 if train else {'desk':14,'xyz':19}[a.scene]):
        raise ValueError('wrong window count')
    frames = sensor_stream(a.root, scene, a.track/f'{a.scene}_40/track.csv', train=train)
    if not train:
        archive = dict(frames)
        frames = archive.items()
    model = SeedMap(max_additions=3072)
    # All arrays use persistent SeedMap row IDs. A match replaces only the
    # stored prior of that Gaussian. No later geometry enters any prior.
    saved, last, camera = torch.empty(0, 6), torch.empty(0, dtype=torch.long), torch.empty(0, 3)
    sources, late = {}, {}
    for i, frame in frames:
        if frame is None:
            continue
        old = copy(model)
        n = len(old.counts)
        model.update(frame)
        add = len(model.counts)-n
        changed = torch.from_numpy(model.counts[:n] != old.counts).nonzero().flatten()
        saved = torch.cat((saved, torch.zeros(add, 6)))
        last = torch.cat((last, torch.full((add,), -1, dtype=torch.long)))
        camera = torch.cat((camera, torch.zeros(add, 3)))
        saved[changed] = torch.cat((old.field.center[changed], old.field.rgb[changed]), 1)
        last[changed] = i
        camera[changed] = torch.as_tensor(frame.pose[:3, 3], dtype=torch.float32)
        if i not in rows:
            continue
        row = rows[i]
        path = folder/(f'{i:06}.pt' if train else f'proposals_{i}.pt')
        x = torch.load(path, map_location='cpu', weights_only=True)['sensor' if train else 'x']
        ids = x['ids']
        p = packed(model.field)
        count = torch.from_numpy(model.counts)[ids]
        if (not torch.equal(p[ids], x['p']) or not torch.equal(count>1, last[ids]>=0)
                or not torch.allclose(count.float().log1p(), x['meta'][:, 1])
                or sha256(ids.numpy().tobytes()).hexdigest() != row['ids_sha']):
            raise ValueError(f'prefix differs at {scene}/{i}')
        sources[i] = dict(prior=saved[ids].clone(), camera=camera[ids].clone(), last=last[ids].clone(),
                          count=count.clone(), ids=ids.clone())
        if not train:
            if row['input_sha'] != model.fingerprint:
                raise ValueError('development map mismatch')
            late[i] = [visibility(p, ids.numpy(), archive[i+8*h]) for h in (1,2,4)
                       if archive.get(i+8*h) is not None]
        if len(sources)%16 == 0:
            print(scene, len(sources), flush=True)
        if len(sources) == len(rows):
            break
    if set(sources) != set(rows):
        raise ValueError('missing prefix')
    a.out.mkdir(exist_ok=True, parents=True)
    if not train:
        torch.save(late, a.out/f'{a.scene}_witness.pt')
    tmp = a.out/f'{a.scene}.tmp'
    torch.save(sources, tmp)
    tmp.replace(a.out/f'{a.scene}.pt')
    print('complete', scene, len(sources), sum(int((v['last']>=0).sum()) for v in sources.values()))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--scene', choices=(*TRAIN, 'desk', 'xyz'), required=True)
    for key in ('root', 'track', 'cache', 'frozen', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    replay(p.parse_args())
