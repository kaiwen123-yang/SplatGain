"""Four hard branches on immutable fr1 maps, independent of all model scores."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from splatgain.seedmap import SeedMap
from splatgain.v3_learn import raster
from splatgain.v3_learn_data import packed, project, sensor_stream, visibility, write_ready
from splatgain.v3b_learn import cost, support


def overlap(v):
    """All site pairs sharing at least one in-frame pixel with a depth return."""
    owners = {}
    for i, (uv, ok, obs) in enumerate(zip(v['uv'], v['inside'], v['obs'])):
        for pixel in uv[ok.bool() & (obs[:, 3] > .12)].tolist():
            owners.setdefault(tuple(pixel), set()).add(i)
    counts = {}
    for indices in owners.values():
        for i in indices:
            for j in indices:
                if i < j:
                    counts[i, j] = counts.get((i, j), 0)+1
    return sorted((i, j, counts[i, j]) for i, j in counts)


def image(p, frame, centers, v):
    """Re-select the 16 nearest projected centers and sort by depth after edits."""
    from scipy.spatial import cKDTree
    uv, z = project(p, frame)
    h, w = frame.size
    keep = np.flatnonzero((z>.05)&(uv[:, 0]>-8)&(uv[:, 0]<w+8)&(uv[:, 1]>-8)&(uv[:, 1]<h+8))
    if len(keep) < 16:
        raise ValueError('too few projected centers')
    ind = keep[cKDTree(uv[keep]).query(centers, k=16)[1]]
    ids = np.take_along_axis(ind, np.lexsort((ind, z[ind]), axis=1), axis=1)
    view = dict(v, uv=v['uv'].repeat_interleave(16, 0))
    a = raster(p[ids.ravel()], view).reshape(len(ids), 16, 4, 5)
    tr = torch.cumprod(1.-a[..., 4:], dim=1)
    return a[:, 0]+(a[:, 1:]*tr[:, :-1]).sum(1)


def score(p, views):
    residual, later = [], []
    for k, (frame, centers, v) in enumerate(views):
        img = image(p, frame, centers, v)
        if k < 2:
            pixel = (v['uv']-v['lens'][2:])/v['lens'][:2]
            normal = v['normal'][:, None]
            scale = (normal*torch.nn.functional.pad(pixel, (0, 1), value=1.)).sum(-1)
            z = img[..., 3]/img[..., 4].clamp_min(1.e-4)
            residual.append((scale*(v['obs'][..., 3]-z)).flatten())
        else:
            later.append(cost(img, v))
    return torch.cat(residual), torch.stack(later)


@torch.no_grad()
def render(a):
    torch.set_num_threads(1)
    scene = '1_'+a.scene
    folder = a.frozen/a.scene
    with (folder/'manifest.csv').open() as f:
        manifest = list(csv.DictReader(f))
    if len(manifest) != {'desk':14, 'xyz':19}[a.scene]:
        raise ValueError('wrong window count')
    # Freeze structural edits and candidate pairs before opening later images.
    plans = {}
    for row in manifest:
        i = int(row['index'])
        x = torch.load(folder/f'proposals_{i}.pt', weights_only=True, map_location='cpu')['x']
        if (row['scene'] != scene or i % 40 != 32 or i in plans or len(x['ids']) != 204
                or sha256(x['ids'].numpy().tobytes()).hexdigest() != row['ids_sha']):
            raise ValueError('wrong sensor packet')
        act = torch.where(x['meta'][:, 0].bool(), 2, 3)
        plans[i] = (row, x, overlap(x['cur']), act)
    obs = dict(sensor_stream(a.root, scene, a.track, train=False))
    result = {}
    for i, (row, x, pairs, act) in plans.items():
        model = SeedMap.load(folder/f'map_{i}.npz')
        if model.fingerprint != row['input_sha']:
            raise ValueError('wrong prefix')
        p = packed(model.field)
        ids = x['ids'].numpy()
        views = []
        for h in (0, -1, 1, 2, 4):
            frame = obs.get(i+8*h)
            if frame is None:
                if h <= 0:
                    raise ValueError('missing decision view')
                continue
            centers = project(p, frame)[0][ids]
            v = x['cur' if h == 0 else 'old'] if h <= 0 else visibility(p, ids, frame)
            if h <= 0 and not np.allclose(v['T'].numpy(), frame.pose):
                raise ValueError('sensor camera mismatch')
            views.append((frame, centers, v))
        seen = torch.stack([support(v) for _, _, v in views[2:]])
        base, reference = score(p, views)
        responses = {}
        def branch(*sites):
            if sites not in responses:
                action = torch.zeros_like(act)
                action[list(sites)] = act[list(sites)]
                logits = torch.nn.functional.one_hot(action, 4).float()
                edited, _, stats = write_ready(model, x, x['p'], logits, max_splits=16)
                if stats['split']+stats['drop'] != len(sites):
                    raise ValueError('wrong hard branches')
                res, future = score(packed(edited.field), views)
                gains = ((reference-future)*seen).sum(0)/seen.sum(0).clamp_min(1)
                if not torch.isfinite(res).all() or not torch.isfinite(gains).all():
                    raise ValueError('invalid branch response')
                responses[sites] = (res, gains)
            return responses[sites]
        for u, v, _ in pairs:
            branch(u)
            branch(v)
            branch(u, v)
        result[a.scene, i] = dict(prefix=row['input_sha'], identity=row['ids_sha'], pairs=pairs,
                                   base=base, seen=seen, responses=responses)
        print(a.scene, i, len(pairs), len(responses), flush=True)
    temp = a.output.with_suffix('.tmp')
    torch.save(result, temp)
    temp.replace(a.output)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--scene', choices=('desk', 'xyz'), required=True)
    for key in ('root', 'track', 'frozen', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    render(p.parse_args())
