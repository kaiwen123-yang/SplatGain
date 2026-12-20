"""Fit on fr2 and choose the mixture on fr3, without opening fr1 inputs."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from experiments.v3h_learn_report import file_sha, save
from experiments.v3h_learn_train import atomic, masked, stack_rows, tensor_map, transfer
from experiments.v3j_learn_train import SEEDS
from splatgain.v3h_learn import TRAIN
from splatgain.v3j_learn import BUDGET
from splatgain.v3j_learn_distribution import ARMS, Forecast


STEPS = 1152
WEIGHTS = (0., .25, .50, .75, 1.)


def corpus(scene):
    if scene not in TRAIN:
        raise ValueError('wrong training fold')
    path = Path('training')/f'{scene}.pt'
    hist = Path('histograms')/f'{scene}.pt'
    prior = torch.load(path, map_location='cpu', weights_only=True)
    saved = torch.load(hist, map_location='cpu', weights_only=True)
    if (saved['scene']!=scene or saved['training'] != file_sha(path)
            or saved['builder'] != file_sha(Path('experiments/v3j_learn_dist_data.py'))
            or saved['distribution'] != file_sha(Path('src/splatgain/v3j_learn_distribution.py'))
            or prior['implementation'] != file_sha(Path('src/splatgain/v3j_learn.py'))):
        raise ValueError('changed training set')
    items = prior['items']
    for record, target in zip(items, saved['histogram'], strict=True):
        record['hist'] = target
    return items, file_sha(hist)


def loss_fn(net, item):
    value, first = net(item['features'])
    target = item['hist']
    valid = item['features']['valid'] & item['seen'][:, None]
    def nll(out):
        return masked(-(target*out.log_softmax(-1)).sum(-1), valid)
    # Integrated squared CDF error on the real (nonuniform) utility axis.
    pred = value.softmax(-1)
    cdf = (pred-target).cumsum(-1)[..., :-1]
    crps = masked((cdf.square()*net.bins.diff()).sum(-1), valid)
    expect = masked(F.smooth_l1_loss(((pred-target)*net.bins).sum(-1),
                                     torch.zeros_like(item['gain']), beta=2., reduction='none'), valid)
    nll1, nll2 = nll(first), nll(value)
    loss = nll2+.4*nll1+.1*crps+.04*expect
    return loss, torch.stack((loss,nll1,nll2,crps,expect)).detach()


def order(seed, step):
    rng = np.random.default_rng([seed, step//576, 470])
    return int(rng.permutation(576)[step%576])


@torch.no_grad()
def calibration(net):
    data, digest = corpus(TRAIN[2])
    rows = stack_rows(data)
    grid = torch.tensor(WEIGHTS, device='cuda')[:,None,None]
    results = []
    for j in range(len(data)):
        ex = tensor_map(lambda t:t[j], rows)
        features = ex['features']
        forecast, _ = net(features)
        expected = (forecast.softmax(-1)*net.bins).sum(-1)
        value = grid*expected+(1.-grid)*features['direct']
        best, proposal = value.masked_fill(~features['valid'], -1.e4).max(-1)
        chosen = best.argsort(dim=-1, descending=True, stable=True)[:, :BUDGET]
        truth = ex['gain'].expand(len(grid), -1, -1).gather(2,proposal[...,None]).squeeze(-1)
        actual = (truth*ex['seen'][None]).gather(1,chosen).sum(-1)
        results.append(torch.cat((actual, ex['seen'].sum().float().view(1))))
    stats = torch.stack(results).sum(0).tolist()
    scores = [s/stats[-1] for s in stats[:-1]]
    return digest, scores


def run(arm, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    folder = Path('dist_fit')/f'{arm}_{seed}'
    folder.mkdir(exist_ok=True, parents=True)
    items, digest = zip(*(corpus(scene) for scene in TRAIN[:2]), strict=True)
    rows = stack_rows(items[0]+items[1])
    net = Forecast(arm).cuda()
    cfg = dict(arm=arm, seed=seed, steps=STEPS, fit_scenes=list(TRAIN[:2]), calibration=TRAIN[2],
               params=sum(p.numel() for p in net.parameters()), digest=list(digest), lr=4.e-5,
               network=net.config, trainer=file_sha(Path(__file__)),
               method=file_sha(Path('src/splatgain/v3j_learn_distribution.py')))
    final, saved = folder/'model.pt', folder/'resume.pt'
    if final.exists():
        chk = torch.load(final, map_location='cpu', weights_only=True)
        if any(chk[k] != v for k,v in cfg.items()) or not chk['complete']:
            raise ValueError('stale forecast model')
        return
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], fused=True, capturable=True)
    logs = []
    if saved.exists():
        old = torch.load(saved, map_location='cpu', weights_only=True)
        if old['config']!=cfg:
            raise ValueError('stale state')
        net.load_state_dict(old['model'])
        opt.load_state_dict(old['optimizer'])
        logs = old['logs']
        del old
    start = perf_counter()
    graph = None
    begin = len(logs)
    def step():
        opt.zero_grad(set_to_none=True)
        loss, stats = loss_fn(net, buf)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        return torch.cat((stats,norm.view(1)))
    print('start', arm, seed, begin, flush=True)
    for i in range(begin, STEPS):
        index = order(seed, i)
        item = tensor_map(lambda t:t[index], rows)
        if graph is None:
            buf = tensor_map(torch.clone, item)
            if i<begin+3:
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
            raise FloatingPointError('invalid fit')
        logs.append(dict(step=i+1, index=index, loss=stats[0], first=stats[1],
                         nll=stats[2], crps=stats[3], expect=stats[4], grad=stats[5]))
        if i in (0,4) or (i+1)%144==0:
            print(arm, seed, i+1, stats[0], round(perf_counter()-start,1),flush=True)
        if (i+1)%576==0:
            atomic(dict(config=cfg, model=net.state_dict(), optimizer=opt.state_dict(), logs=logs), saved)
    net.eval()
    save(folder/'steps.csv', logs)
    cal, scores = calibration(net)
    if not np.isfinite(scores).all():
        raise ValueError('invalid calibration')
    atomic(dict(**cfg, cal_digest=cal, scores=scores, grid=list(WEIGHTS), model=net.state_dict(),
                peak=int(torch.cuda.max_memory_reserved()/2**20), complete=True), final)
    print('complete', arm, seed, scores, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=ARMS, required=True)
    p.add_argument('--seed', choices=SEEDS, type=int, required=True)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(.055)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.arm, a.seed)
