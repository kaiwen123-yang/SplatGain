"""Matched training runs on the original 288 registered v3b windows."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from splatgain.v3.tum import role
from splatgain.v3_learn import composite
from splatgain.v3b_learn import cost, hypotheses, signed, support, witness
from splatgain.v3h_learn import ARMS, TRAIN, JointOperator


def atomic(value, path):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def register(cache):
    cases, digests = [], []
    for scene in TRAIN:
        folder = cache/scene
        manifest = folder/'checked.csv'
        digest = sha256(manifest.read_bytes())
        with manifest.open() as f:
            lines = list(csv.DictReader(f))
        if len(lines) != 96 or len({int(r['index']) for r in lines}) != 96:
            raise ValueError('need 96 unique registered windows per training scene')
        group = []
        for line in lines:
            i = int(line['index'])
            path = folder/f'{i:06}.pt'
            digest.update(sha256(path.read_bytes()).digest())
            row = torch.load(path, weights_only=True, map_location='cpu')
            stamps = [int(line[k]) for k in ('one', 'two', 'four') if line[k]]
            times = [int(line['prior']), i, *stamps]
            x = row['sensor']
            if (row['scene'] != scene or line['scene'] != scene or row['source'] != line['track_sha']
                    or row['stamps'] != stamps or row['prior'] != times[0] or row['index'] != i
                    or not stamps or times != sorted(set(times)) or len(row['future']) != 3
                    or any(t % 8 or role(t, 40) != 'sensor' for t in times)
                    or any(v['inside'].any() for v in row['future'][len(stamps):])
                    or len(x['p']) != 204 or len(torch.unique(x['ids'])) != 204
                    or sha256(x['ids'].numpy().tobytes()).hexdigest() != line['ids_sha']):
                raise ValueError(f'inconsistent manifest at {scene}/{i}')
            group.append(dict(x=x, future=dict(enumerate(row['future'])), teacher=row['teacher']))
        digests.append(digest.hexdigest())
        cases.append(group)
    return cases, digests


def tensor_map(fn, tree):
    return {k:tensor_map(fn, v) for k, v in tree.items()} if isinstance(tree, dict) else fn(tree)


def stack_rows(rows):
    """One H2D upload per field instead of thousands of scalar transfers."""
    if isinstance(rows[0], dict):
        return {k:stack_rows([row[k] for row in rows]) for k in rows[0]}
    return torch.stack(rows).cuda(non_blocking=True)


def transfer(dest, src):
    for k, v in src.items():
        if isinstance(v, dict):
            transfer(dest[k], v)
        else:
            dest[k].copy_(v)


def labels(x, out, future):
    # Same losses and 1/2/4-keyframe acceptance convention as v3b. All
    # hypothetical targets use the current prediction with stopped gradients.
    p, q, r = hypotheses(x, out.delta, out.raw_pose)
    effect = torch.stack([witness(p, q, r, v) for v in future], 1)
    valid = torch.stack([support(v) for v in future], 1)
    value = effect*valid[..., None]
    gain = value.sum(1)/valid.sum(1, keepdim=True).clamp_min(1)
    tail = value[:, 1:].sum(1)/valid[:, 1:].sum(1, keepdim=True).clamp_min(1)
    fee = torch.stack([p.new_full((), v) for v in (.1, .8, .5, .1, .5)])
    wait = (value[:, 0] > fee)*(2./3.)*(tail-fee)
    return gain, wait, (-tail).relu(), valid.any(1), valid[:, 0] & valid[:, 1:].any(1)


def masked(value, mask):
    return (value*mask).sum()/mask.sum().clamp_min(1)


NAMES = ('loss', 'forecast', 'wait', 'risk', 'camera', 'distill', 'direct',
         'valid', 'tail', 'defer', 'edit', 'drop', 'split_requested', 'grad_norm')


def objective(net, item):
    x = item['x']
    output = net(x)
    future = tuple(item['future'].values())
    with torch.no_grad():
        target, wait, risk, ok, late = labels(x, output, future)
    f, d, h = output.prediction.chunk(3, -1)
    def loss(a, b, mask):
        return masked(F.smooth_l1_loss(signed(a), signed(b), reduction='none').mean(1), mask)
    a, b, c = loss(f, target, ok), loss(d, wait, late), loss(h, risk, late)
    camera = F.smooth_l1_loss(output.camera_gain, masked(target[:, 3]-target[:, 0], ok), beta=.02)
    teacher = item['teacher']['both' if net.route == 'full' else 'cur']
    distill = F.smooth_l1_loss(output.delta, teacher)
    _, _, r = hypotheses(x, output.delta, output.raw_pose)
    direct = sum(masked(cost(composite(r, v)[0], v), support(v)) for v in future)/3.
    objective = a+.65*b+.35*c+.15*camera+.65*distill+.003*direct
    act = output.logits.argmax(1)
    stats = torch.stack((objective, a, b, c, camera, distill, direct, ok.sum(), late.sum(),
                         output.defer.sum(), (act == 1).sum(), (act == 2).sum(), (act == 3).sum()))
    return objective, stats.detach()


def order(seed, step):
    s = step % len(TRAIN)
    rng = np.random.default_rng([seed, s, step//288])
    return s, int(rng.permutation(96)[(step//3) % 96])


def train(a):
    torch.manual_seed(a.seed)
    folder = a.output/f'{a.arm}_{a.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    model, resume = folder/'model.pt', folder/'resume.pt'
    cpu, digest = register(a.cache)
    net = JointOperator(a.arm, a.width, a.depth, a.heads)
    config = dict(format='v3h-block-v1', network=net.config, arm=a.arm, tokens=1024,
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
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.01, fused=True, capturable=True)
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
    p.add_argument('--steps', type=int, default=576)
    p.add_argument('--width', type=int, default=768)
    p.add_argument('--depth', type=int, default=6)
    p.add_argument('--heads', type=int, default=12)
    p.add_argument('--lr', type=float, default=2.e-5)
    p.add_argument('--eager', action='store_true')
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(.07)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(a)
