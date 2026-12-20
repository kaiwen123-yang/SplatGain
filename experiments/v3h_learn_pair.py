"""Profile predicted and re-associated four-branch interactions on frozen fr1 pairs."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from splatgain.v3h_learn import load, reduced, system


def save(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def heads(net, x):
    """Capture the same middle-layer site and camera heads used for the actual edit."""
    values = {}
    def remember(k):
        def capture(module, inputs, result):
            values[k] = result
        return capture
    hooks = [net.site.register_forward_hook(remember('site')),
             net.camera.register_forward_hook(remember('camera'))]
    try:
        net(x)
    finally:
        for hook in hooks:
            hook.remove()
    return values['site'], values['camera']


def predictions(x, site, camera):
    """The response is the action derivative at the original point, without learned XYZ."""
    _, (A, C, B, r, w) = system(x, True)
    a, d, _ = site.unbind(-1)
    w = w*(1.5*a.tanh()).exp().repeat_interleave(4).repeat(2)
    damping = torch.cat((.25+F.softplus(camera), .05+F.softplus(d)))
    J = torch.cat((A, C), 1)
    scores = {}
    for mode in ('raw', 'camera', 'joint'):
        design = J.clone()
        if mode == 'raw':
            design.zero_()
        elif mode == 'camera':
            design[:, 6:] = 0.
        g, H, _ = reduced(design, B, r, w, damping)
        scores[mode] = (g-.5*H.diagonal(), -H)
    return J.double(), w.double(), damping.double(), scores


def energy(Y, J, w, damping):
    """Common evaluation target. Refit one camera and old offsets after each re-render."""
    K = J.T @ (w[:, None]*J) + torch.diag(damping)
    z = torch.linalg.solve(K, J.T @ (w[:, None]*Y))
    return .5*((w[:, None]*(Y-J@z).square()).sum(0)+(damping[:, None]*z.square()).sum(0))


def choices(single, pair, u, v):
    a, b = single[u], single[v]
    gain = torch.stack((a*0., a, b, a+b+pair[u, v]))
    return int(gain.argmax())


def analyze(key, item, obs, seed, model):
    x = item['sensor']
    if (item['identity'] != obs['identity'] or item['prefix'] != obs['prefix']
            or sha256(x['ids'].numpy().tobytes()).hexdigest() != item['identity']):
        raise ValueError('unaligned decisions')
    site, camera = heads(model, x)
    J, w, damping, modes = predictions(x, site, camera)
    responses = obs['responses']
    keys = [(), *responses]
    Y = torch.stack([obs['base']]+[v[0] for v in responses.values()], 1).double()
    E = dict(zip(keys, energy(Y, J, w, damping).tolist(), strict=True))
    raw = dict(zip(keys, (.5*(w[:, None]*Y.square()).sum(0)).tolist(), strict=True))
    scene, index = key
    for u, v, hits in obs['pairs']:
        def observed(e):
            return e[u,]+e[v,]-e[()]-e[u, v]
        both = int((obs['seen'][:, u] & obs['seen'][:, v]).sum())
        future = [0.]+[float(responses[k][1].double().sum()) for k in [(u,), (v,), (u, v)]]
        row = dict(scene=scene, index=index, seed=seed, i=u, j=v, pixels=hits,
                   born_i=int(x['meta'][u, 0]), born_j=int(x['meta'][v, 0]),
                   both_seen=both, measured=observed(E), measured_raw=observed(raw),
                   gain_i=future[1], gain_j=future[2], gain_ij=future[3],
                   future=future[3]-future[1]-future[2])
        for mode, (single, pair) in modes.items():
            diag = choices(single, torch.zeros_like(pair), u, v)
            full = choices(single, pair, u, v)
            row[mode] = float(pair[u, v])
            row[mode+'_diag_choice'] = diag
            row[mode+'_choice'] = full
            row[mode+'_gain_delta'] = future[full]-future[diag]
        yield row


def summary(rows, scene, seed):
    def array(key):
        return np.asarray([r[key] for r in rows])
    y = array('measured')
    immediate = np.abs(y) >= 1.e-9
    z = array('future')
    late = (np.abs(z) >= .01) & (array('both_seen') > 0)
    for mode in ('zero', 'raw', 'camera', 'joint'):
        pred = np.zeros_like(y) if mode == 'zero' else array(mode)
        delta = np.zeros_like(z) if mode == 'zero' else array(mode+'_gain_delta')
        changed = (0 if mode == 'zero' else
                   int((array(mode+'_choice') != array(mode+'_diag_choice')).sum()))
        yield dict(scene=scene, seed=seed, mode=mode, pairs=len(y),
                   immediate=int(immediate.sum()), correct=int(((pred*y > 0)&immediate).sum()),
                   mae=float(np.abs(pred-y).mean()), raw_mae=float(np.abs(pred-array('measured_raw')).mean()),
                   later=int(late.sum()), later_positive=int(((z>0)&late).sum()),
                   later_correct=int(((pred*z > 0)&late).sum()), changed=changed,
                   better=int((delta>.01).sum()), worse=int((delta<-.01).sum()),
                   gain_delta=float(delta.sum()))


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    dev = torch.load(args.dev, weights_only=True, map_location='cpu')
    obs = {}
    for scene in ('desk', 'xyz'):
        block = torch.load(args.responses/f'{scene}.pt', weights_only=True, map_location='cpu')
        if any(key[0] != scene for key in block):
            raise ValueError('unknown scene')
        obs.update(block)
    if set(dev) != set(obs) or len(dev) != 33:
        raise ValueError('incomplete development set')
    rows, totals = [], []
    for seed in (11, 29, 47):
        net, route, tokens = load(args.fit/f'joint_{seed}'/'model.pt', device='cpu')
        if net.seed != seed or net.label != 'joint' or route != 'full' or tokens != 1024:
            raise ValueError('wrong weights')
        for key in sorted(dev):
            rows.extend(analyze(key, dev[key], obs[key], seed, net))
        for scene in ('desk', 'xyz'):
            subset = [r for r in rows if r['scene']==scene and r['seed']==seed]
            totals.extend(summary(subset, scene, seed))
        print('evaluated', seed, len(rows), flush=True)
    totals.extend(summary(rows, 'pooled', 'all'))
    args.out.mkdir(exist_ok=True, parents=True)
    save(args.out/'pairs.csv', rows)
    save(args.out/'pair_summary.csv', totals)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for key in ('fit', 'responses', 'dev', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    run(p.parse_args())
