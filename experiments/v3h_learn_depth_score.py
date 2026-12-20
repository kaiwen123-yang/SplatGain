"""Score sealed 6/12/24-layer hard writes with and without whole split families."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.v3h_learn_pair_render import image
from splatgain.seedmap import SeedMap
from splatgain.v3_learn import composite, proposal
from splatgain.v3_learn_data import packed, project, sensor_stream, visibility, write_ready
from splatgain.v3b_learn import cost, support


def gate(x, record):
    action = record['logits'].argmax(1)
    logits = record['logits']
    ids = (action == 3).nonzero().flatten()
    if len(ids) > 16:
        margin = logits[:, 3]-logits[:, :3].amax(1)
        order = torch.argsort(margin[ids], descending=True, stable=True)
        action[ids[order[16:]]] = 1
    if (action[record['defer']] != 0).any():
        raise ValueError('deferred action changed the map')
    return proposal(x, SimpleNamespace(**record)), action


def local(x, points, action, v):
    """Exact deployed choice evaluated in the old, frozen per-point context."""
    base = cost(composite(x['p'], v)[0], v)
    values = torch.stack([base]+[cost(composite(points, v, op)[0], v)
                                  for op in ('edit', 'drop', 'split')], 1)
    return base-values.gather(1, action[:, None]).flatten()


def rollback(m, x, proposed, act):
    """Restore split parents and remove all their children. Other edits remain."""
    def apply(a):
        return write_ready(m, x, proposed, torch.nn.functional.one_hot(a, 4).float(), max_splits=16)
    edited, gather, counts = apply(act)
    q = packed(edited.field)
    if not counts['split']:
        return q, q, counts
    original, other, _ = apply(torch.where(act == 3, 0, act))
    p = packed(original.field)
    n = len(p)
    split = x['ids'][act == 3]
    if (not torch.equal(gather[:n], other) or not torch.equal(gather[n:], split)
            or len(q) != n+len(split)):
        raise ValueError('inconsistent parent/child gather')
    restored = q[:n].clone()
    restored[torch.searchsorted(other, split)] = x['p'][act == 3]
    if not torch.equal(restored, p):
        raise ValueError('whole-family rollback was not exact')
    return q, p, counts


def measure(x, m, record, views, seen):
    values, act = gate(x, record)
    q, undo, counts = rollback(m, x, values, act)
    def reduce(a):
        return (torch.stack(a)*seen).sum(0)/seen.sum(0).clamp_min(1)
    def actual(points):
        return reduce([base-cost(image(points, frame, centers, v), v)
                       for frame, centers, v, base in views])
    gain = actual(q)
    without = actual(undo) if counts['split'] else gain
    conditional = reduce([local(x, values, act, v) for _, _, v, _ in views])
    if not all(torch.isfinite(g).all() for g in (gain, without, conditional)):
        raise ValueError('nonfinite output')
    family = gain-without
    return dict(**counts, deferred=int(record['defer'].sum()), valid=int(seen.any(0).sum()),
                gain_sum=float(gain.sum()), repair=int((gain>1.e-6).sum()), harm=int((gain< -1.e-6).sum()),
                conditional=float(conditional.sum()), reverted=float(without.sum()),
                split_effect=float(family.sum()), split_better=int((family>1.e-6).sum()),
                split_worse=int((family< -1.e-6).sum()), other_changed=int(((act==0)&(gain.abs()>1.e-6)).sum()))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    items = []
    for seed in (11, 29, 47):
        for arm in ('joint', 'diag'):
            path = a.predictions/f'{a.depth}_{arm}_{seed}.pt'
            item = torch.load(path, weights_only=True, map_location='cpu')
            meta = item['meta']
            if ((meta['arm'], meta['seed'], meta['depth']) != (arm, seed, a.depth)
                    or meta['steps'] != 576 or len(item['outputs']) != 33):
                raise ValueError('wrong model')
            items.append(item)
    folder = a.frozen/a.scene
    with (folder/'manifest.csv').open() as f:
        manifest = list(csv.DictReader(f))
    if len(manifest) != {'desk':14, 'xyz':19}[a.scene]:
        raise ValueError('incomplete comparison')
    obs = dict(sensor_stream(a.root, '1_'+a.scene, a.track, train=False))
    rows = []
    for row in manifest:
        i = int(row['index'])
        m = SeedMap.load(folder/f'map_{i}.npz')
        x = torch.load(folder/f'proposals_{i}.pt', weights_only=True, map_location='cpu')['x']
        if (i%40 != 32 or row['scene'] != '1_'+a.scene or m.fingerprint != row['input_sha']
                or sha256(x['ids'].numpy().tobytes()).hexdigest() != row['ids_sha']):
            raise ValueError('input fingerprint mismatch')
        p = packed(m.field)
        ids = x['ids'].numpy()
        views = []
        for h in (1, 2, 4):
            frame = obs.get(i+8*h)
            if frame is None:
                continue
            centers = project(p, frame)[0][ids]
            v = visibility(p, ids, frame)
            base = cost(image(p, frame, centers, v), v)
            views.append((frame, centers, v, base))
        seen = torch.stack([support(v) for _, _, v, _ in views])
        for item in items:
            record = item['outputs'][a.scene, i]
            if (record['identity'], record['prefix']) != (row['ids_sha'], row['input_sha']):
                raise ValueError('source changed')
            meta = item['meta']
            result = measure(x, m, record, views, seen)
            rows.append(dict(scene='1_'+a.scene, index=i, depth=a.depth, arm=meta['arm'],
                             seed=meta['seed'], **result))
        print(a.scene, i, len(rows), flush=True)
    tmp = a.output.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(a.output)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for key in ('frozen', 'track', 'root', 'predictions', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--scene', choices=('desk', 'xyz'), required=True)
    p.add_argument('--depth', type=int, choices=(6, 12, 24), required=True)
    run(p.parse_args())
