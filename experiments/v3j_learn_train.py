"""Train equal-budget edit forecasts and matched controls on fr2/fr3 only."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.v3h_learn_report import file_sha, save
from experiments.v3h_learn_train import atomic, masked, order, stack_rows, tensor_map, transfer
from splatgain.v3h_learn import TRAIN
from splatgain.v3j_learn import ARMS, BUDGET, Allocator


STEPS = 864
SEEDS = (11, 29, 47)


def objective(net, item):
    data = item['features']
    value, first = net(data)
    if net.arm == 'myopic':
        target, seen = data['direct'], data['observed']
    else:
        target, seen = item['gain'], item['seen']
    valid = data['valid'] & seen[:, None]
    y = (.5*target).asinh()
    def regress(pred):
        return masked(F.smooth_l1_loss(pred, y, reduction='none', beta=.5), valid)
    # Concentrate regret on consequential errors, including wrong-sign edits.
    # Each site is allowed one action and each frame only K selected sites.
    optimal = y.masked_fill(~valid, -1.e4)
    best, label = optimal.max(-1)
    masked_prediction = value.masked_fill(~valid, -1.e4)
    rank = masked_prediction.amax(-1)
    weight = best.clamp(0, 4.)
    action = masked(F.cross_entropy(masked_prediction, label, reduction='none')*weight, seen)
    threshold = best.topk(BUDGET).values[-1].clamp_min(0)
    margin = rank-rank.topk(BUDGET).values[-1].detach()
    allocation = masked((weight+.1)*F.binary_cross_entropy_with_logits(
        margin, (best>threshold).float(), reduction='none'), seen)
    risk = masked(((-y).clamp(0, 4.)*value.sigmoid()), valid)
    terms = [regress(value), regress(first), action, allocation, risk]
    loss = sum(c*v for c, v in zip((1., .4, .08, .15, .1), terms, strict=True))
    return loss, torch.stack([loss, *terms]).detach()


def keys(seed, step):
    scene, sample = order(seed, step)
    # Sweep all three perturbations for every real case, balanced within epoch.
    level = (sample+step//288) % 3
    return scene, sample, level


def tensors(folder):
    rows, digests = [], []
    for scene in TRAIN:
        path = folder/f'{scene}.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if (saved['scene'] != scene or len(saved['items']) != 288 or len(set(saved['indices'])) != 96
                or saved['implementation'] != file_sha(Path('src/splatgain/v3j_learn.py'))
                or saved['pipeline'] != file_sha(Path('experiments/v3j_learn_data.py'))):
            raise ValueError('wrong training corpus or intervention')
        digests.append(file_sha(path))
        rows.extend(saved['items'])
    return stack_rows(rows), digests


def load(path, device='cpu'):
    chk = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if (chk['format'] != 'v3j-allocated-1' or chk['scenes'] != list(TRAIN)
            or chk['steps'] != STEPS or chk['budget'] != BUDGET or not chk['complete']
            or chk['implementation'] != file_sha(Path('src/splatgain/v3j_learn.py'))):
        raise ValueError('wrong training provenance')
    net = Allocator(**chk['network'])
    net.load_state_dict(chk['model'], strict=True)
    net.seed = chk['seed']
    return net.eval().to(device)


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    folder = a.fit/f'{a.arm}_{a.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    final, resume = folder/'model.pt', folder/'resume.pt'
    rows, digests = tensors(a.training)
    net = Allocator(a.arm).cuda().train()
    cfg = dict(format='v3j-allocated-1', scenes=list(TRAIN), digest=digests, budget=BUDGET,
               network=net.config, seed=a.seed, lr=a.lr, steps=a.steps,
               implementation=file_sha(Path('src/splatgain/v3j_learn.py')), trainer=file_sha(Path(__file__)),
               params=sum(p.numel() for p in net.parameters()))
    print('start', cfg, flush=True)
    if final.exists():
        saved = torch.load(final, map_location='cpu', weights_only=True)
        if not saved['complete'] or any(saved[k] != v for k, v in cfg.items()):
            raise ValueError('stale model')
        return
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=.01, fused=True, capturable=True)
    logs = []
    if resume.exists():
        old = torch.load(resume, map_location='cpu', weights_only=True)
        if old['config'] != cfg:
            raise ValueError('wrong resume file')
        logs = old['logs']
        net.load_state_dict(old['model'])
        opt.load_state_dict(old['optimizer'])
        del old
    start = perf_counter()
    graph = None
    begin = len(logs)
    def step():
        opt.zero_grad(set_to_none=True)
        loss, stats = objective(net, buf)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        return torch.cat((stats, norm.view(1)))
    for i in range(begin, a.steps):
        s, j, level = keys(a.seed, i)
        item = tensor_map(lambda t:t[s*288+j*3+level], rows)
        if graph is None:
            buf = tensor_map(torch.clone, item)
            if i < begin+3:
                values = step()
            else:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    values = step()
                graph.replay()
        else:
            transfer(buf, item)
            graph.replay()
        stats = values.tolist()
        if not np.isfinite(stats).all():
            raise FloatingPointError('nonfinite step')
        fields = ['loss', 'forecast', 'initial', 'action', 'allocation', 'risk', 'grad_norm']
        logs.append(dict(step=i+1, scene=TRAIN[s], sample=j, magnitude_mm=(0, 15, 40)[level],
                         **dict(zip(fields, stats, strict=True))))
        if i in (begin, begin+4) or (i+1)%96 == 0 or i+1 == a.steps:
            print(a.arm, a.seed, i+1, round(stats[0], 5), 'reserved_MiB',
                  int(torch.cuda.max_memory_reserved()/2**20), 'sec', round(perf_counter()-start, 2))
        if (i+1)%288 == 0 and i+1 < a.steps:
            atomic(dict(config=cfg, model=net.state_dict(), optimizer=opt.state_dict(), logs=logs), resume)
    if not all(torch.isfinite(param).all() for param in net.parameters()):
        raise FloatingPointError('nonfinite weights')
    save(folder/'steps.csv', logs)
    atomic(dict(**cfg, complete=True, model=net.state_dict(),
                peak=int(torch.cuda.max_memory_reserved()/2**20)), final)
    print('complete', a.arm, a.seed)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--training', type=Path, default=Path('training'))
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--seed', type=int, choices=SEEDS, required=True)
    p.add_argument('--lr', type=float, default=4.e-5)
    p.add_argument('--steps', type=int, default=STEPS)
    args = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(.065)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(args)
