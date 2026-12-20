"""Validate v3i training order, transfer weights and frozen decisions."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.v3h_learn_report import file_sha, save
from experiments.v3h_learn_train import order
from experiments.v3i_learn_train import NAMES, cases
from splatgain.v3i_learn import ARMS, TRAIN, load


def report(a):
    torch.set_num_threads(1)
    data, digests = cases(a)
    models, logs, decisions = [], [], []
    for arm in ARMS:
        for seed in (11, 29, 47):
            folder = a.fit/f'{arm}_{seed}'
            path = folder/'model.pt'
            meta = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
            source = 'plain' if arm == 'plain' else 'joint'
            base = a.base/f'{source}_{seed}'/'model.pt'
            if (meta['network'] != dict(arm=arm, width=768, depth=6, heads=12) or
                    meta['params'] != 42728360 or meta['steps'] != 288 or meta['digest'] != digests
                    or meta['seed'] != seed or meta['lr'] != 5.e-6 or meta['source_lr'] != 1.e-4
                    or meta['base_sha'] != file_sha(base)):
                raise ValueError('mismatched continuation')
            net, route, tokens = load(path, 'cpu')
            if any(not torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError('nonfinite weights')
            del net
            with (folder/'steps.csv').open() as f:
                rows = list(csv.DictReader(f))
            if len(rows) != 288:
                raise ValueError('short run')
            for j, row in enumerate(rows):
                s, sample = order(seed, j)
                if (int(row['step']) != j+1 or row['scene'] != TRAIN[s] or int(row['sample']) != sample
                        or not np.isfinite([float(row[k]) for k in NAMES]).all()):
                    raise ValueError('training order or objective mismatch')
            sha = file_sha(path)
            models.append(dict(arm=arm, seed=seed, source=source, tokens=tokens, params=meta['params'],
                               steps=288, model_sha256=sha, base_sha256=meta['base_sha'],
                               steps_sha256=file_sha(folder/'steps.csv')))
            for mm in (0,15,40):
                block = [r for r in rows if (0,15,40)[int(r['sample'])%3] == mm]
                if len(block) != 96:
                    raise ValueError('unmatched dose')
                metrics = {k:float(np.mean([float(r[k]) for r in block])) for k in NAMES}
                logs.append(dict(arm=arm, seed=seed, magnitude_mm=mm, windows=len(block), **metrics))
            for label in (('joint','joint_full','joint_no_undo') if arm == 'joint' else (arm,)):
                packet = a.decisions/f'{label}_{seed}.pt'
                header = torch.load(packet, weights_only=True, map_location='cpu')
                if (header['model_sha'] != sha or header['arm'] != label or header['seed'] != seed
                        or len(header['decisions']) != 99):
                    raise ValueError('mismatched sealed plan')
                decisions.append(dict(arm=label, seed=seed, policy=header['policy'],
                                      plans=99, sha256=file_sha(packet)))
    for name in ('joint','diag'):
        for seed in (11,29,47):
            packet = a.decisions/f'v3h_{name}_{seed}.pt'
            header = torch.load(packet, weights_only=True, map_location='cpu')
            if (header['model_sha'] != file_sha(a.base/f'{name}_{seed}'/'model.pt')
                    or len(header['decisions']) != 99 or header['seed'] != seed):
                raise ValueError('mismatched v3h control')
            decisions.append(dict(arm='v3h_'+name, seed=seed, policy=header['policy'],
                                  plans=99, sha256=file_sha(packet)))
    sources = []
    for s, scene in enumerate(TRAIN):
        group = data[s]
        sources.append(dict(scene=scene, windows=len(group), reversible=sum(int(c['revision'][:, 9].sum())
                            for c in group), packet_digest=digests[s], source_sha256=digests[s+3]))
    a.out.mkdir(exist_ok=True, parents=True)
    for label, rows in [('sources',sources), ('models',models), ('training',logs), ('decisions',decisions)]:
        save(a.out/f'{label}.csv', rows)
        print(label, len(rows), flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for k in ('cache','sources','fit','base','decisions'):
        p.add_argument('--'+k, type=Path, default=Path(k))
    p.add_argument('--out', type=Path, default=Path('results/v3i/learn'))
    report(p.parse_args())
