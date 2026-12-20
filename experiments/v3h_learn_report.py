"""Validate model receipts and training steps. No development outcomes here."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from experiments.v3h_learn_train import NAMES, order, register
from splatgain.v3h_learn import ARMS, TRAIN, load


def save(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def file_sha(path):
    digest = sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def audit(fit, cache, out):
    torch.set_num_threads(1)
    data, digest = register(cache)
    receipts, epochs = [], []
    for arm in ARMS:
        for seed in (11, 29, 47):
            folder = fit/f'{arm}_{seed}'
            model = folder/'model.pt'
            weights = torch.load(model, weights_only=True, map_location='cpu', mmap=True)
            network = dict(arm=arm, width=768, depth=6, heads=12)
            if (weights['digest'] != digest or weights['steps'] != 576 or weights['lr'] != 2.e-5
                    or weights['seed'] != seed or weights['tokens'] != 1024
                    or weights['network'] != network or weights['params'] != 42620965):
                raise ValueError('unmatched training')
            net, route, tokens = load(model, device='cpu')
            if any(not torch.isfinite(value).all() for value in net.parameters()):
                raise ValueError('nonfinite parameters')
            first = net(data[0][0]['x'], tokens, route)
            for field in ('delta', 'logits', 'prediction', 'pose', 'joint'):
                if not torch.isfinite(getattr(first, field)).all():
                    raise ValueError('nonfinite inference')
            with (folder/'steps.csv').open() as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 576:
                raise ValueError('short run')
            for i, row in enumerate(rows):
                scene, sample = order(seed, i)
                if ((row['scene'], int(row['sample']), int(row['step'])) != (TRAIN[scene], sample, i+1)
                        or not np.isfinite([float(row[k]) for k in NAMES]).all()):
                    raise ValueError('order or objective mismatch')
            for epoch in (1, 2):
                samples = rows[(epoch-1)*288:epoch*288]
                values = {k:round(np.mean([float(r[k]) for r in samples]), 7) for k in NAMES}
                epochs.append(dict(arm=arm, seed=seed, epoch=epoch, windows=len(samples), **values))
            receipts.append(dict(arm=arm, seed=seed, tokens=tokens, steps=len(rows),
                                 params=weights['params'], model_sha256=file_sha(model),
                                 steps_sha256=file_sha(folder/'steps.csv')))
            print(arm, seed, epochs[-2]['loss'], epochs[-1]['loss'], flush=True)
    out.mkdir(exist_ok=True, parents=True)
    save(out/'models.csv', receipts)
    save(out/'epochs.csv', epochs)
    save(out/'data.csv', [dict(scene=s, windows=len(d), digest=h)
                          for s, d, h in zip(TRAIN, data, digest, strict=True)])


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--cache', type=Path, default=Path('cache'))
    p.add_argument('--out', type=Path, default=Path('results/v3h/learn'))
    args = p.parse_args()
    audit(args.fit, args.cache, args.out)
