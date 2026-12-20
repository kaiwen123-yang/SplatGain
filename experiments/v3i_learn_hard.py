"""Hard edits at fixed development rays, including exact source retraction."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import torch

from experiments.v3h_learn_pair_render import image
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packed, project, sensor_stream, write_ready
from splatgain.v3b_learn import cost, support


ARMS = ('joint', 'joint_full', 'joint_no_undo', 'diag', 'no_source', 'no_revision',
        'wrong_source', 'plain', 'v3h_joint', 'v3h_diag')


def action(plan):
    logits = plan['logits']
    act = logits.argmax(1)
    ids = torch.where(act == 3)[0]
    if len(ids) > 16:
        order = (logits[ids, 3]-logits[ids, :3].amax(1)).argsort(descending=True, stable=True)
        act[ids[order[16:]]] = 1
    if ((act[plan['revoke']] != 1).any() or (act[plan['defer']] != 0).any()
            or not torch.isfinite(plan['points']).all()):
        raise ValueError('invalid action')
    return act


def quality(p, future):
    costs = []
    rgb = absolute = 0.
    hit = valid = 0
    for frame, centers, v in future:
        img = image(p, frame, centers, v)
        costs.append(cost(img, v))
        mask = v['inside'].bool() & (v['obs'][..., 3] > .12)
        ok = mask & (img[..., 4]>.01)
        depth = img[..., 3]/img[..., 4].clamp_min(1.e-4)
        col = img[..., :3]+.05*(1.-img[..., 4:])
        valid += int(mask.sum())
        hit += int(ok.sum())
        absolute += float((depth-v['obs'][..., 3]).abs()[ok].double().sum())
        rgb += float((col-v['obs'][..., :3])[mask].double().square().sum())
    return torch.stack(costs), dict(rays=valid, hits=hit, z_abs_m=absolute, rgb_sse=rgb)


def write(m, x, rev, plan, prior):
    act = action(plan)
    edited, gather, counts = write_ready(m, x, plan['points'],
                                        torch.nn.functional.one_hot(act, 4).float(), max_splits=16)
    revoke = plan['revoke']
    if revoke.any():
        if not rev[revoke, 9].bool().all():
            raise ValueError('no previous source')
        old = x['ids'][revoke]
        new = torch.searchsorted(gather[:len(gather)-counts['split']], old)
        if not torch.equal(gather[new], old):
            raise ValueError('retracted source disappeared')
        q = torch.cat((edited.field.center[new], edited.field.rgb[new]), 1)
        if not torch.allclose(q, prior[revoke], atol=1.e-6, rtol=1.e-6):
            raise ValueError('routed retraction differs from snapshot')
        edited.field.center[new] = prior[revoke, :3]
        edited.field.rgb[new] = prior[revoke, 3:]
        edited.counts[new.numpy()] -= 1
        if (edited.counts < 1).any():
            raise ValueError('last source removed')
    return packed(edited.field), counts, act


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    state = torch.load(a.state, map_location='cpu', weights_only=True)
    decisions = {}
    for arm in ARMS:
        for seed in (11, 29, 47):
            data = torch.load(a.decisions/f'{arm}_{seed}.pt', weights_only=True, map_location='cpu')
            if data['seed'] != seed or data['arm'] != arm or set(data['decisions']) != set(state):
                raise ValueError('wrong model or missing packets')
            decisions[arm, seed] = data['decisions']
    folder = a.frozen/a.scene
    with (folder/'manifest.csv').open() as f:
        windows = list(csv.DictReader(f))
    if len(windows) != {'desk':14, 'xyz':19}[a.scene] or len(state) != 99:
        raise ValueError('missing windows')
    snapshots = torch.load(a.sources/f'{a.scene}.pt', map_location='cpu', weights_only=True)
    labels = torch.load(a.sources/f'{a.scene}_witness.pt', map_location='cpu', weights_only=True)
    obs = dict(sensor_stream(a.root, '1_'+a.scene, a.track, train=False))
    tmp = a.output.with_suffix('.tmp')
    writer = None
    with tmp.open('w', newline='') as f:
        for row in windows:
            i = int(row['index'])
            m = SeedMap.load(folder/f'map_{i}.npz')
            x = torch.load(folder/f'proposals_{i}.pt', weights_only=True, map_location='cpu')['x']
            ids = x['ids']
            if (i%40 != 32 or m.fingerprint != row['input_sha']
                    or sha256(ids.numpy().tobytes()).hexdigest() != row['ids_sha']
                    or not torch.equal(ids, snapshots[i]['ids'])):
                raise ValueError('wrong prefix')
            original = packed(m.field)
            frames = [obs[i+8*h] for h in (1,2,4) if obs.get(i+8*h) is not None]
            future = [(frame, project(original, frame)[0][ids.numpy()], v)
                      for frame, v in zip(frames, labels[i], strict=True)]
            seen = torch.stack([support(v) for _, _, v in future])
            if not all(torch.allclose(v['T'], torch.as_tensor(frame.pose, dtype=v['T'].dtype))
                       for frame, _, v in future):
                raise ValueError('wrong witness')
            def reduced(gains):
                return (gains*seen).sum(0)/seen.sum(0).clamp_min(1)
            for mm in (0, 15, 40):
                key = a.scene, i, mm
                entry = state[key]
                q, rev = entry['p'], entry['revision']
                if (not torch.equal(ids, entry['ids']) or not torch.equal(q[:, 3:], x['p'][:, 3:])
                        or not torch.equal(q[:, :3], x['p'][:, :3]+rev[:, :3])):
                    raise ValueError('unregistered pose change')
                m.field.center[ids] = q[:, :3]
                trial = dict(x, p=q)
                base, stats = quality(packed(m.field), future)
                for (arm, seed), data in decisions.items():
                    plan = data[key]
                    p, counts, act = write(m, trial, rev, plan, snapshots[i]['prior'])
                    measured, score = quality(p, future)
                    gain = reduced(base-measured)
                    if not torch.isfinite(gain).all() or score['rays'] != stats['rays']:
                        raise ValueError('invalid post-edit measurements')
                    reference = action(decisions['joint_no_undo', seed][key])
                    result = dict(scene=a.scene, index=i, magnitude_mm=mm, arm=arm, seed=seed,
                                  **counts, deferred=int(plan['defer'].sum()), revoke=int(plan['revoke'].sum()),
                                  changed=int((act != reference).sum()), valid=int(seen.any(0).sum()),
                                  gain_sum=float(gain.double().sum()), harm=int((gain< -1.e-6).sum()),
                                  repair=int((gain>1.e-6).sum()), **score, base_hits=stats['hits'],
                                  base_z_abs_m=stats['z_abs_m'], base_rgb_sse=stats['rgb_sse'])
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(result), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(result)
                f.flush()
                print(a.scene, i, mm, flush=True)
    tmp.replace(a.output)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--scene', choices=('desk','xyz'), required=True)
    for key in ('root','track','frozen','sources','state','decisions','output'):
        p.add_argument('--'+key, type=Path, required=True)
    run(p.parse_args())
