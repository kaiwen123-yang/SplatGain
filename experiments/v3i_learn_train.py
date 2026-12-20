"""Continue v3h on exact previous-source snapshots and controlled SE(3) corrections."""
from argparse import ArgumentParser
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.v3h_learn_train import (atomic, labels, masked, order, register, stack_rows,
                                         tensor_map, transfer)
from experiments.v3h_learn_report import file_sha
from splatgain.v3_learn import composite, edit, rot
from splatgain.v3b_learn import cost, hypotheses, signed, support
from splatgain.v3i_learn import ARMS, TRAIN, RevisionOperator, source_delta


def revise(x, src, index, magnitude, salt):
    """Express a controlled latest-source pose change in the post-revision packet.

    The old projected ray grids and other contributors stay frozen. Actual
    per-match undo states come from replay. Neither labels nor future views
    can enter the correction. All methods share one field for each prefix.
    """
    count = src['count']
    if (not torch.equal(x['ids'], src['ids']) or (src['last'] > index).any()
            or not torch.equal(src['last'] >= 0, count > 1)
            or not torch.allclose(count.float().log1p(), x['meta'][:, 1])):
        raise ValueError('wrong identity or chronology')
    p = x['p']
    valid = count > 1
    weight = 1./count.float()
    old = src['prior']
    # Recover the individual latest XYZ from the actual running mean.
    newest = (p[:, :3]-old[:, :3])*count[:, None]+old[:, :3]
    generator = torch.Generator().manual_seed(40001*salt+index)
    # All rows of a given source frame share a common rigid motion.
    axes = F.normalize(torch.randn(index+1, 2, 3, generator=generator), dim=-1)
    move, axis = axes[src['last'].clamp_min(0)].unbind(1)
    origin = src['camera']
    offset = ((rot(axis*(.35*magnitude))-torch.eye(3)) @
              (newest-origin).unsqueeze(-1)).squeeze(-1)+magnitude*move
    shift = offset*(weight*valid)[:, None]
    q = p.clone()
    q[:, :3] += shift
    center = (old[:, :3]-q[:, :3])*valid[:, None]
    color = (old[:, 3:]-q[:, 16:])*valid[:, None]
    flags = torch.stack((valid, valid & (magnitude > 0.), weight*valid), 1)
    return dict(x, p=q), torch.cat((shift, center, color, flags), 1)


def cases(a):
    data, digests = register(a.cache)
    for salt, (scene, group) in enumerate(zip(TRAIN, data), 1):
        path = a.sources/f'{scene}.pt'
        snapshots = torch.load(path, weights_only=True, map_location='cpu')
        digests.append(file_sha(path))
        with (a.cache/scene/'checked.csv').open() as f:
            rows = list(csv.DictReader(f))
        for j, (case, row) in enumerate(zip(group, rows, strict=True)):
            index = int(row['index'])
            case['x'], case['revision'] = revise(case['x'], snapshots[index], index,
                                                 (0., .015, .04)[j%3], salt)
    return data, digests


def undo_truth(x, revision, future):
    p = x['p']
    q = edit(p, source_delta(revision))
    y = torch.stack([cost(composite(p, v)[0], v)-cost(composite(q, v)[0], v) for v in future])
    mask = torch.stack([support(v) for v in future])
    return (y*mask).sum(0)/mask.sum(0).clamp_min(1), mask.any(0) & revision[:, 9].bool()


NAMES = ('loss', 'forecast', 'wait', 'risk', 'camera', 'distill', 'direct', 'trust',
         'inverse', 'sources_seen', 'revoke', 'defer', 'edit', 'drop', 'split_requested', 'grad_norm')


def objective(net, item):
    x = item['x']
    rev = item['revision']
    out = net(x, revision=rev)
    future = tuple(item['future'].values())
    with torch.no_grad():
        target, wait, risk, ok, late = labels(x, replace(out, delta=out.proposed_delta), future)
        undo, eligible = undo_truth(x, rev, future)
    f, d, h = out.prediction.chunk(3, -1)
    def loss(a, b, mask):
        return masked(F.smooth_l1_loss(signed(a), signed(b), reduction='none').mean(1), mask)
    a, b, c = loss(f, target, ok), loss(d, wait, late), loss(h, risk, late)
    camera = F.smooth_l1_loss(out.camera_gain, masked(target[:, 3]-target[:, 0], ok), beta=.02)
    distill = F.smooth_l1_loss(out.proposed_delta, item['teacher']['both'])
    _, _, r = hypotheses(x, out.proposed_delta, out.raw_pose)
    direct = sum(masked(cost(composite(r, v)[0], v), support(v)) for v in future)/3.
    trust = masked(F.binary_cross_entropy_with_logits(
        out.trust_logit, torch.sigmoid(-undo/.75), reduction='none'), eligible)
    inverse = masked(F.smooth_l1_loss(signed(out.undo_gain), signed(undo), reduction='none'), eligible)
    objective = a+.65*b+.35*c+.15*camera+.65*distill+.003*direct+.4*trust+.5*inverse
    act = out.logits.argmax(1)
    stats = torch.stack((objective, a, b, c, camera, distill, direct, trust, inverse, eligible.sum(),
                         out.revoke.sum(), out.defer.sum(), (act == 1).sum(), (act == 2).sum(),
                         (act == 3).sum()))
    return objective, stats.detach()


def initialize(a, digests):
    # Common starting state isolates all geometric source interventions.
    base = 'plain' if a.arm == 'plain' else 'joint'
    path = a.base/f'{base}_{a.seed}'/'model.pt'
    old = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if (old['format'] != 'v3h-block-v1' or old['digest'] != digests[:3] or old['seed'] != a.seed
            or old['arm'] != base or old['steps'] != 576 or not old['complete']
            or old['network'] != dict(arm=base, depth=6, width=768, heads=12)):
        raise ValueError('incompatible base model')
    net = RevisionOperator(a.arm)
    extra = [k for k in net.state_dict() if k not in old['model']]
    if not all(k.split('.')[0] in ('source', 'credibility', 'inverse', 'evidence') for k in extra):
        raise ValueError('unexpected uninitialized parameters')
    net.load_state_dict(dict(net.state_dict(), **old['model']), strict=True)
    return net, file_sha(path), extra


def train(a):
    torch.manual_seed(a.seed)
    folder = a.output/f'{a.arm}_{a.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    model, resume = folder/'model.pt', folder/'resume.pt'
    cpu, digest = cases(a)
    net, base_sha, extra = initialize(a, digest)
    config = dict(format='v3i-revise-v1', base_sha=base_sha, source_lr=a.source_lr, network=net.config, arm=a.arm, tokens=1024,
                  seed=a.seed, route=net.route, steps=a.steps, scenes=list(TRAIN),
                  digest=digest, lr=a.lr, params=sum(p.numel() for p in net.parameters()))
    if model.exists():
        saved = torch.load(model, weights_only=True, map_location='cpu')
        if not saved['complete'] or any(saved[k] != v for k, v in config.items()):
            raise ValueError('incompatible result')
        print('already complete', a.arm, a.seed)
        return
    rows = stack_rows([item for scene in cpu for item in scene])
    net = net.cuda().train()
    params = dict(net.named_parameters())
    opt = torch.optim.AdamW([dict(params=[p for k,p in params.items() if k not in extra], lr=a.lr),
                             dict(params=[params[k] for k in extra], lr=a.source_lr)],
                            weight_decay=.01, fused=True, capturable=True)
    logs = []
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location='cpu')
        if state['config'] != config:
            raise ValueError('refuse to resume incompatible model')
        net.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        logs = state['logs']
        del state
    print('start', config, 'at', len(logs), flush=True)
    start = perf_counter()
    def step():
        opt.zero_grad(set_to_none=True)
        loss, stats = objective(net, buf)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        return torch.cat((stats, norm.view(1)))
    graph = None
    begin = len(logs)
    for i in range(begin, a.steps):
        scene, sample = order(a.seed, i)
        item = tensor_map(lambda v: v[scene*96+sample], rows)
        if graph is None:
            buf = tensor_map(torch.clone, item)
            if i < begin+3 or a.eager:
                values = step()
            else:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    values = step()
                graph.replay()
        else:
            transfer(buf, item)
            graph.replay()
        numbers = values.tolist()
        if not np.isfinite(numbers).all():
            raise FloatingPointError(f'nonfinite update at {i+1}')
        logs.append(dict(step=i+1, scene=TRAIN[scene], sample=sample, **dict(zip(NAMES, numbers, strict=True))))
        if i in (begin, begin+4) or (i+1) % 48 == 0 or i+1 == a.steps:
            print(a.arm, a.seed, i+1, 'loss', round(numbers[0], 6), 'peak_MiB',
                  round(torch.cuda.max_memory_reserved()/2**20), 'sec',
                  round(perf_counter()-start, 2), flush=True)
        if (i+1) % 144 == 0 and i+1 < a.steps:
            atomic(dict(config=config, model=net.state_dict(), optimizer=opt.state_dict(), logs=logs), resume)
    if not all(torch.isfinite(param).all().item() for param in net.parameters()):
        raise FloatingPointError('nonfinite parameters')
    with (folder/'steps.tmp').open('w', newline='') as f:
        writer = csv.DictWriter(f, list(logs[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(logs)
    (folder/'steps.tmp').replace(folder/'steps.csv')
    atomic(dict(**config, model=net.state_dict(), complete=True), model)
    print('complete', a.arm, a.seed, 'peak_MiB', round(torch.cuda.max_memory_reserved()/2**20),
          'sec', round(perf_counter()-start, 2), flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('cache'))
    p.add_argument('--output', type=Path, default=Path('fit'))
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--seed', type=int, choices=(11, 29, 47), required=True)
    p.add_argument('--steps', type=int, default=288)
    p.add_argument('--sources', type=Path, default=Path('sources'))
    p.add_argument('--base', type=Path, default=Path('base'))
    p.add_argument('--lr', type=float, default=5.e-6)
    p.add_argument('--source-lr', type=float, default=1.e-4)
    p.add_argument('--eager', action='store_true')
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(.07)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(a)
