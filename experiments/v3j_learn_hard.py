"""Rerender the same future rays after actual v3i or v3j morphology and rollback."""
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np
import torch

from experiments.s9_report import read
from experiments.v3h_learn_pair_render import image
from experiments.v3h_learn_report import file_sha
from experiments.v3h_stream_report import publish
from experiments.v3i_learn_hard import write
from experiments.v3j_learn_infer import LABELS, SEEDS
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packed, project, sensor_stream
from splatgain.v3b_learn import cost, support
from splatgain.v3j_learn import ACTIONS, BUDGET


def quality(p, future):
    measured = []
    rays = hits = ok10 = 0
    z_abs_m = rgb_sse = 0.
    for frame, centers, v in future:
        img = image(p, frame, centers, v)
        measured.append(cost(img, v))
        mask = v['inside'].bool() & (v['obs'][..., 3]>.12)
        visible = mask & (img[..., 4]>.01)
        error = (img[..., 3]/img[..., 4].clamp_min(1.e-4)-v['obs'][..., 3]).abs()
        rgb = img[..., :3]+.05*(1.-img[..., 4:])
        rays += int(mask.sum())
        hits += int(visible.sum())
        ok10 += int((visible & (error<=.10)).sum())
        z_abs_m += float(error[visible].double().sum())
        rgb_sse += float((rgb-v['obs'][..., :3])[mask].double().square().sum())
    return torch.stack(measured), dict(rays=rays, hits=hits, ok10=ok10, z_abs_m=z_abs_m, rgb_sse=rgb_sse)


def load(path):
    return torch.load(path, weights_only=True, map_location='cpu')


def decisions(a, state):
    data = {}
    labels, folder = LABELS, 'decisions'
    if a.exploratory:
        from experiments.v3j_learn_dist_infer import LABELS as dist_labels
        labels, folder = dist_labels, 'dist_decisions'
    for row in read(a.out/'decisions.csv'):
        arm, seed = row['arm'], int(row['seed'])
        path = a.root/folder/f'{arm}_{seed}.pt'
        record = load(path)
        if (file_sha(path) != row['decisions_sha256'] or record['sha'] != row['model_sha256']
                or (record['arm'], record['seed']) != (arm, seed) or (arm, seed) in data
                or set(record['decisions']) != set(state)):
            raise ValueError('wrong decision manifest')
        data[arm, seed] = record['decisions']
    if set(data) != set(labels):
        raise ValueError('incomplete equal-budget comparison')
    for seed in SEEDS:
        old = load(a.root/'v3i'/'decisions'/f'joint_{seed}.pt')
        if (old['arm']!='joint' or old['seed']!=seed or old['policy']!='evidence'
                or set(old['decisions']) != set(state)):
            raise ValueError('wrong v3i checkpoint')
        data['v3i', seed] = old['decisions']
    return data


@torch.no_grad()
def evaluate(a):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    state = load(a.root/'dev_state.pt')
    if len(state) != 99:
        raise ValueError('missing frozen cases')
    plans = decisions(a, state)
    # Only after checking every decision do we open later observations.
    scene = a.scene
    folder = a.root/'frozen'/scene
    frozen = read(folder/'manifest.csv')
    frames = dict(sensor_stream(a.root/'data', '1_'+scene, a.root/'tracks'/f'1_{scene}.csv', train=False))
    sources = load(a.root/'sources'/f'{scene}.pt')
    late = load(a.root/'sources'/f'{scene}_witness.pt')
    for row in frozen:
        i = int(row['index'])
        dest = a.shards/scene
        dest.mkdir(exist_ok=True, parents=True)
        name = f'{i}_{a.mm}'
        if (dest/f'{name}.csv').exists():
            continue
        key = (scene, i, a.mm)
        model = SeedMap.load(folder/f'map_{i}.npz')
        record = state[key]
        q, rev, ids = record['p'], record['revision'], record['ids']
        original = packed(model.field)
        if (model.fingerprint != row['input_sha'] or not torch.equal(ids, sources[i]['ids'])
                or not torch.equal(q[:, :3], original[ids, :3]+rev[:, :3])
                or not torch.equal(q[:, 3:], original[ids, 3:])):
            raise ValueError('wrong immutable input')
        views = [frames[i+h*8] for h in (1,2,4) if frames.get(i+h*8) is not None]
        future = [(v, project(original, v)[0][ids.numpy()], label)
                  for v, label in zip(views, late[i], strict=True)]
        if not all(np.allclose(v.pose, label['T'].numpy()) for v, _, label in future):
            raise ValueError('wrong later cameras')
        seen = torch.stack([support(v) for _, _, v in future])
        model.field.center[ids] = q[:, :3]
        # write_ready only needs born flags for its rejection log.
        x = dict(ids=ids, p=q, meta=load_input_meta(a.root, scene, i))
        base, reference = quality(packed(model.field), future)
        records = []
        for (arm, seed), table in plans.items():
            plan = table[key]
            result, counts, act = write(model, x, rev, plan, sources[i]['prior'])
            value, metrics = quality(result, future)
            utility = ((base-value)*seen).sum(0)/seen.sum(0).clamp_min(1)
            if (not torch.isfinite(utility).all() or metrics['rays'] != reference['rays']
                    or not torch.equal(plan['revoke'] & ~rev[:,9].bool(), torch.zeros_like(plan['revoke']))):
                raise ValueError('inconsistent rollback or witnesses')
            changed, flipped = -1, -1
            frequencies = {k:0 for k in ACTIONS}
            if arm != 'v3i':
                labels = plan['act']
                if (counts['edited'] != BUDGET or counts['drop'] or counts['split']
                        or not torch.equal(labels.bool(), act.bool()) or
                        not torch.equal(labels == 1, plan['revoke'])):
                    raise ValueError('not an equal-cost edit')
                frequencies = {op:int((labels==j+1).sum()) for j,op in enumerate(ACTIONS)}
                changed = int((labels != plans['direct',0][key]['act']).sum())
                if seed:
                    baseline = 'distribution' if a.exploratory else 'joint'
                    flipped = int((labels != plans[baseline,seed][key]['act']).sum())
            records.append(dict(scene=scene, index=i, magnitude_mm=a.mm, arm=arm, seed=seed,
                                **counts, revoke=int(plan['revoke'].sum()), **frequencies,
                                changed_vs_direct=changed, changed_vs_joint=flipped,
                                valid=int(seen.any(0).sum()), gain_sum=float(utility.double().sum()),
                                harm=int((utility< -1.e-6).sum()), repair=int((utility>1.e-6).sum()),
                                **metrics, **{'base_'+k:v for k,v in reference.items()}))
        publish(dest, name, records)
        print('verified', scene, i, a.mm, len(records), flush=True)


def load_input_meta(root, scene, i):
    return load(root/'dev.pt')[scene, i]['sensor']['meta']


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, default=Path('results/v3j/learn'))
    p.add_argument('--shards', type=Path, default=Path('hard'))
    p.add_argument('--scene', choices=('desk','xyz'), required=True)
    p.add_argument('--mm', type=int, choices=(0,15,40), required=True)
    p.add_argument('--exploratory', action='store_true')
    args = p.parse_args()
    if args.exploratory:
        args.out /= 'exploratory'
        args.shards /= 'exploratory'
    evaluate(args)
