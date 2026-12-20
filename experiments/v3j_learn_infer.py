"""Seal hard allocations before opening any later witness or held-out query."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import torch

from experiments.s9_report import read
from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import atomic
from experiments.v3h_stream_report import publish
from experiments.v3i_learn_infer import packets
from experiments.v3j_learn_train import keys, load, SEEDS, STEPS
from splatgain.v3h_learn import TRAIN
from splatgain.v3j_learn import ARMS, BUDGET, prepare, plan


FIXED = ('direct', 'consensus', 'direct_no_undo', 'expand')
PROBES = ('disable_exchange', 'disable_undo')
LABELS = [(arm, 0) for arm in FIXED]+[(arm, seed) for seed in SEEDS for arm in ARMS+PROBES]


def checkpoint(root, arm, seed):
    if (arm, seed) not in LABELS:
        raise ValueError('unknown decision rule')
    if not seed:
        return None
    return root/'fit'/f'{"joint" if arm in PROBES else arm}_{seed}'/'model.pt'


def model(root, arm, seed, device):
    path = checkpoint(root, arm, seed)
    if path is None:
        return None, ''
    net = load(path, device)
    if net.seed != seed or net.arm != ('joint' if arm in PROBES else arm):
        raise ValueError('wrong model or training seed')
    return net, file_sha(path)


def decide(arm, net, data, props):
    if arm in ('direct', 'direct_no_undo'):
        value = data['direct']
    elif arm == 'consensus':
        # Lower-confidence estimate. Penalize disagreement only if both views
        # have valid depth. Scores stay in the same v3i surrogate units.
        now = data['current'][..., 0].sinh()*2.
        old = data['past'][..., 0].sinh()*2.
        present = data['static'][:, 24:28].bool().any(1) & data['hist'][:, :4].bool().any(1)
        value = data['direct']-.5*(now-old).abs()*present[:, None]
    elif arm == 'expand':
        # Keep the broaden action alone, then choose the top K measured benefits.
        value = data['direct'].clone()
        value[:, 2] += 1.e4
    else:
        device = next(net.parameters()).device
        feed = {k:t.to(device) for k,t in data.items()}
        value = net(feed, intervene=(arm == 'disable_exchange'))[0].cpu()
    return plan(data, props, value, no_undo=arm in ('direct_no_undo', 'disable_undo'))


def audit(root, out):
    models, curves = [], []
    digest = [file_sha(root/'training'/f'{s}.pt') for s in TRAIN]
    for seed in SEEDS:
        for arm in ARMS:
            path = checkpoint(root, arm, seed)
            chk = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            net, sha = model(root, arm, seed, 'cpu')
            if (chk['trainer'] != file_sha(Path('experiments/v3j_learn_train.py'))
                    or chk['digest'] != digest or chk['params'] != sum(p.numel() for p in net.parameters())
                    or not all(torch.isfinite(t).all() for t in net.parameters())):
                raise ValueError('stale weights')
            logs = read(path.parent/'steps.csv')
            if len(logs) != STEPS:
                raise ValueError('incomplete training')
            for i, rec in enumerate(logs):
                s, j, k = keys(seed, i)
                if (rec['scene'] != TRAIN[s] or int(rec['sample']) != j or int(rec['step']) != i+1
                        or int(rec['magnitude_mm']) != (0,15,40)[k]):
                    raise ValueError('wrong training schedule')
            models.append(dict(arm=arm, seed=seed, params=chk['params'], steps=STEPS, budget=BUDGET,
                               lr=chk['lr'], peak_reserved_mib=chk['peak'], model_sha256=sha,
                               trainer=chk['trainer'], implementation=chk['implementation'],
                               **dict(zip(TRAIN,digest,strict=True))))
            for start in range(0,STEPS,288):
                fields = ('loss','forecast','initial','action','allocation','risk','grad_norm')
                curves.append(dict(arm=arm, seed=seed, epoch=start//288+1,
                                   **{k:mean(float(r[k]) for r in logs[start:start+288]) for k in fields}))
    if len(set(v['params'] for v in models)) != 1:
        raise ValueError('parameter mismatch')
    out.mkdir(exist_ok=True, parents=True)
    publish(out,'models',models)
    publish(out,'training',curves)
    print('verified', len(models), 'models,', STEPS*len(models), 'steps')


@torch.no_grad()
def seal(root, folder, out, device):
    dev = packets(root/'dev.pt', root/'sources')
    inputs = {key:prepare(v['x'], v['revision']) for key,v in dev.items()}
    old = torch.load(root/'dev_state.pt', map_location='cpu', weights_only=True)
    if (set(dev) != set(old) or any(not torch.equal(v['x']['p'], old[k]['p'])
            or not torch.equal(v['x']['ids'], old[k]['ids'])
            or not torch.equal(v['revision'], old[k]['revision']) for k,v in dev.items())):
        raise ValueError('different v3i proposals')
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for arm, seed in LABELS:
        net, sha = model(root, arm, seed, device)
        decisions = {k:decide(arm, net, data, props) for k, (data,props) in inputs.items()}
        if arm == 'direct':
            reference = decisions
        diff = sum(int((p['act'] != reference[k]['act']).sum()) for k,p in decisions.items())
        path = folder/f'{arm}_{seed}.pt'
        atomic(dict(arm=arm, seed=seed, sha=sha, decisions=decisions), path)
        count = sum(int(p['act'].bool().sum()) for p in decisions.values())
        if count != BUDGET*len(dev):
            raise ValueError('not an equal allocation')
        rows.append(dict(arm=arm, seed=seed, windows=len(dev), edits=count, changed_vs_direct=diff,
                         model_sha256=sha, decisions_sha256=file_sha(path)))
        print(arm, seed, count, diff)
    out.mkdir(exist_ok=True, parents=True)
    publish(out, 'decisions', rows)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, default=Path('results/v3j/learn'))
    p.add_argument('--folder', type=Path, default=Path('decisions'))
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.03)
    audit(a.root, a.out)
    seal(a.root, a.folder, a.out, a.device)
