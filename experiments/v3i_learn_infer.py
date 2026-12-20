"""Seal development proposals without opening any later or query views."""
from argparse import ArgumentParser
from pathlib import Path
from time import sleep

import torch

from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import atomic, stack_rows, tensor_map, transfer
from experiments.v3i_learn_train import revise
from splatgain.v3_learn import proposal
from splatgain.v3i_learn import ARMS, load


def packets(dev, sources):
    inputs = torch.load(dev, map_location='cpu', weights_only=True)
    if len(inputs) != 33:
        raise ValueError('wrong sensor input count')
    result = {}
    for salt, scene in enumerate(('desk', 'xyz'), 11):
        snapshots = torch.load(sources/f'{scene}.pt', map_location='cpu', weights_only=True)
        for i in sorted(snapshots):
            if i%40 != 32:
                raise ValueError('wrong development split')
            item = inputs[scene, i]
            for mm in (0, 15, 40):
                x, revision = revise(item['sensor'], snapshots[i], i, mm/1000., salt)
                result[scene, i, mm] = dict(x=x, revision=revision)
    if len(result) != 99:
        raise ValueError('incomplete development packets')
    return result


@torch.no_grad()
def seal(net, policy, buf, rows, keys, device):
    def decide():
        x, revision = buf['x'], buf['revision']
        if policy == 'v3h':
            out = net(x)
            revoke, trust = torch.zeros_like(out.defer), torch.ones_like(out.regret)
        else:
            out = net(x, revision=revision, policy=policy)
            revoke, trust = out.revoke, out.reliability
        return dict(points=proposal(x, out), logits=out.logits, defer=out.defer,
                    revoke=revoke, trust=trust)
    graph = None
    plans = {}
    for j, key in enumerate(keys):
        transfer(buf, tensor_map(lambda v:v[j], rows))
        if device == 'cpu' or j < 3:
            record = decide()
        else:
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    record = decide()
            graph.replay()
        plans[key] = tensor_map(lambda v:v.detach().clone(), record)
    packed = {k:torch.stack([p[k] for p in plans.values()]).cpu() for k in record}
    plans = {key:{k:v[j] for k,v in packed.items()} for j,key in enumerate(keys)}
    for plan in plans.values():
        if (any(not torch.isfinite(v).all() for v in plan.values()) or
                not (plan['logits'].argmax(1)[plan['revoke']] == 1).all()
                or plan['defer'][plan['revoke']].any()):
            raise ValueError('invalid write')
    return plans


def run(a):
    torch.set_num_threads(1)
    dev = packets(a.dev, a.sources)
    a.out.mkdir(exist_ok=True, parents=True)
    if a.seed in (None, 11):
        atomic({k:dict(p=v['x']['p'].clone(), ids=v['x']['ids'].clone(), revision=v['revision'])
                for k,v in dev.items()}, a.state)
    keys = sorted(dev)
    if a.device == 'cuda':
        rows = stack_rows([dev[k] for k in keys])
    else:
        def stack(items):
            return ({k:stack([i[k] for i in items]) for k in items[0]}
                    if isinstance(items[0], dict) else torch.stack(items))
        rows = stack([dev[k] for k in keys])
    buf = tensor_map(lambda v:v[0].clone(), rows)
    # No performance comparison. All arms use the same device for inference.
    for seed in ([a.seed] if a.seed else (11, 29, 47)):
        for arm in (*ARMS, 'v3h_joint', 'v3h_diag'):
            legacy = arm.startswith('v3h_')
            model = (a.base if legacy else a.fit)/f'{arm.removeprefix("v3h_")}_{seed}'/'model.pt'
            while not model.is_file():
                if not a.follow:
                    raise FileNotFoundError(model)
                sleep(4)
            net, route, tokens = load(model, device=a.device)
            if (net.seed != seed or net.label != arm.removeprefix('v3h_')
                    or tokens != 1024 or route != 'full' or net.config['depth'] != 6):
                raise ValueError('wrong model')
            policies = ('v3h',) if legacy else (('evidence','full','no_undo') if arm == 'joint'
                                                else ('evidence',))
            weight = file_sha(model)
            for policy in policies:
                label = arm if policy in ('evidence','v3h') else 'joint_'+policy
                dst = a.out/f'{label}_{seed}.pt'
                if not dst.exists():
                    plans = seal(net, policy, buf, rows, keys, a.device)
                    atomic(dict(seed=seed, arm=label, policy=policy, model_sha=weight, decisions=plans), dst)
                saved = torch.load(dst, weights_only=True, map_location='cpu')
                if (saved['model_sha'] != weight or saved['policy'] != policy
                        or set(saved['decisions']) != set(dev)):
                    raise ValueError('stale decisions')
                print(label, seed, 'revoke', sum(int(r['revoke'].sum())
                                                for r in saved['decisions'].values()), flush=True)
            del net


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for k, path in [('dev','dev.pt'), ('state','dev_state.pt'), ('sources','sources'), ('out','decisions'),
                    ('base','base'), ('fit','fit')]:
        p.add_argument('--'+k, type=Path, default=Path(path))
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    p.add_argument('--follow', action='store_true')
    p.add_argument('--seed', type=int, choices=(11, 29, 47))
    a = p.parse_args()
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.06)
        with torch.cuda.stream(torch.cuda.Stream()):
            run(a)
    else:
        run(a)
