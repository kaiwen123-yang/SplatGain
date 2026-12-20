"""Seal same-device, same-precision 6/12/24 layer write decisions on fr1."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import NAMES, atomic, order, register
from splatgain.v3h_learn import TRAIN, load


def validate(model, depth, arm, seed, digest):
    weights = torch.load(model, weights_only=True, map_location='cpu', mmap=True)
    network = dict(arm=arm, width=768, depth=depth, heads=12)
    if (weights['digest'] != digest or weights['steps'] != 576 or weights['lr'] != 2.e-5
            or weights['seed'] != seed or weights['tokens'] != 1024
            or weights['network'] != network or weights['params'] != 42620965+(depth-6)*7087872):
        raise ValueError('mismatched training')
    csv_path = model.parent/'steps.csv'
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 576:
        raise ValueError('incomplete run')
    for i, row in enumerate(rows):
        scene, sample = order(seed, i)
        if ((row['scene'], int(row['sample']), int(row['step'])) != (TRAIN[scene], sample, i+1)
                or not np.isfinite([float(row[k]) for k in NAMES]).all()):
            raise ValueError('order or objective mismatch')
    return dict(depth=depth, arm=arm, seed=seed, params=weights['params'], steps=len(rows),
                epoch_1=float(np.mean([float(r['loss']) for r in rows[:288]])),
                epoch_2=float(np.mean([float(r['loss']) for r in rows[288:]])),
                model_sha=file_sha(model), steps_sha=file_sha(csv_path))


@torch.no_grad()
def seal(model, packets, dst, meta):
    net, route, tokens = load(model, device='cpu')
    if any(not torch.isfinite(v).all() for v in net.parameters()):
        raise ValueError('nonfinite parameters')
    outputs = {}
    for key, item in sorted(packets.items()):
        x = item['sensor']
        if (key[0] not in ('desk', 'xyz') or key[1]%40 != 32
                or sha256(x['ids'].numpy().tobytes()).hexdigest() != item['identity']):
            raise ValueError('wrong fr1 packet')
        out = net(x, tokens, route)
        tensors = {k:getattr(out, k).clone() for k in ('pose', 'delta', 'logits', 'defer')}
        if not all(torch.isfinite(v).all() for v in tensors.values()):
            raise ValueError('nonfinite decision')
        outputs[key] = dict(identity=item['identity'], prefix=item['prefix'], **tensors)
    atomic(dict(meta=meta, outputs=outputs), dst)


def run(a):
    torch.set_num_threads(2)
    packets = torch.load(a.dev, weights_only=True, map_location='cpu')
    if len(packets) != 33:
        raise ValueError('incomplete comparison')
    _, digest = register(a.cache)
    a.output.mkdir(exist_ok=True, parents=True)
    folder = a.root/('fit' if a.depth == 6 else f'fit{a.depth}')
    for seed in (11, 29, 47):
        for arm in ('joint', 'diag'):
            name = f'{arm}_{seed}'
            model = folder/name/'model.pt'
            while not model.is_file():
                if not a.follow:
                    raise FileNotFoundError(model)
                time.sleep(5)
            dst = a.output/f'{a.depth}_{name}.pt'
            meta = validate(model, a.depth, arm, seed, digest)
            print('verified', meta, flush=True)
            if not dst.exists():
                seal(model, packets, dst, meta)
            receipt = torch.load(dst, map_location='cpu', weights_only=True)
            if receipt['meta'] != meta or set(receipt['outputs']) != set(packets):
                raise ValueError('stale receipt')
            print('sealed', dst.name, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--depth', type=int, choices=(6, 12, 24), required=True)
    p.add_argument('--cache', type=Path, default=Path('cache'))
    p.add_argument('--dev', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('depth'))
    p.add_argument('--follow', action='store_true')
    run(p.parse_args())
