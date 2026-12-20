"""Seal training-only calibration before reading any fr1 development packet."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import torch

from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import atomic, stack_rows, tensor_map
from experiments.v3h_stream_report import publish, read
from experiments.v3i_learn_infer import packets
from experiments.v3j_learn_dist_train import order, STEPS, WEIGHTS
from experiments.v3j_learn_train import SEEDS
from splatgain.v3h_learn import TRAIN
from splatgain.v3j_learn import BUDGET, plan, prepare
from splatgain.v3j_learn_distribution import ARMS, Forecast


PROBES = ('dist_off', 'dist_no_undo')
METHODS = ARMS+tuple(k+'_raw' for k in ARMS)+PROBES
LABELS = [('direct', 0)]+[(arm, seed) for arm in METHODS for seed in SEEDS]


def base(arm):
    return 'distribution' if arm in PROBES else arm.removesuffix('_raw')


def checkpoint(arm, seed):
    return Path('dist_fit')/f'{base(arm)}_{seed}'/'model.pt'


def audit(out):
    result, config = [], {}
    fit_sha = [file_sha(Path('histograms')/f'{s}.pt') for s in TRAIN]
    for arm in ARMS:
        table = []
        for seed in SEEDS:
            path = checkpoint(arm,seed)
            chk = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
            logs = read(path.parent/'steps.csv')
            if (not chk['complete'] or chk['arm']!=arm or chk['seed']!=seed
                    or chk['steps']!=STEPS or len(logs)!=STEPS or chk['fit_scenes']!=list(TRAIN[:2])
                    or chk['calibration']!=TRAIN[2] or chk['grid'] != list(WEIGHTS)
                    or chk['digest']+[chk['cal_digest']] != fit_sha
                    or chk['trainer'] != file_sha(Path('experiments/v3j_learn_dist_train.py'))
                    or chk['method'] != file_sha(Path('src/splatgain/v3j_learn_distribution.py'))
                    or any(order(seed,j)!=int(r['index']) or j+1!=int(r['step']) for j,r in enumerate(logs))
                    or not all(torch.isfinite(p).all() for p in chk['model'].values())):
                raise ValueError('inconsistent fold, steps or weights')
            digest = file_sha(path)
            for w, score in zip(WEIGHTS,chk['scores'],strict=True):
                table.append(dict(arm=arm, seed=seed, steps=STEPS, params=chk['params'], weight=w,
                                  proxy_gain=score, peak_mib=chk['peak'], model_sha256=digest,
                                  fit_1=fit_sha[0], fit_2=fit_sha[1], calibration=fit_sha[2]))
        # Same weight for all three seeds of each algorithm. Prefer the lower
        # neural contribution if two grid points are exactly tied.
        chosen = max(WEIGHTS,key=lambda w:mean(r['proxy_gain'] for r in table if r['weight']==w))
        for r in table:
            r['selected'] = int(r['weight']==chosen)
            if r['selected']:
                config[arm,r['seed']] = (chosen,r['model_sha256'])
        result.extend(table)
        print('calibrated', arm, chosen, flush=True)
    if len({r['params'] for r in result})!=1:
        raise ValueError('capacity changed')
    out.mkdir(exist_ok=True, parents=True)
    publish(out, 'calibration', result)
    return config


def load_model(arm, seed, cfg):
    path = checkpoint(arm,seed)
    weight, expected = cfg[base(arm),seed]
    if file_sha(path)!=expected:
        raise ValueError('different model')
    chk = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    net = Forecast(**chk['network'])
    net.load_state_dict(chk['model'], strict=True)
    return net.cuda().eval(), 1. if arm.endswith('_raw') else weight, expected


def forecast(net, data, off):
    output = net(data, disable=off)[0]
    return (output.softmax(-1)*net.bins).sum(-1)


def blend(data, props, expected, weight, arm):
    score = weight*expected+(1.-weight)*data['direct']
    return plan(data, props, score, no_undo=arm=='dist_no_undo')


@torch.no_grad()
def seal(a):
    cfg = audit(a.out)
    # The calibration manifest is already on disk. No role here for future rays.
    dev = packets(Path('dev.pt'), Path('sources'))
    frozen = torch.load(Path('dev_state.pt'), weights_only=True, map_location='cpu')
    if set(frozen)!=set(dev) or any(not torch.equal(v['x']['p'],frozen[k]['p'])
            or not torch.equal(v['x']['ids'],frozen[k]['ids'])
            or not torch.equal(v['revision'],frozen[k]['revision']) for k,v in dev.items()):
        raise ValueError('not the v3i split')
    inputs = {k:prepare(row['x'],row['revision']) for k,row in dev.items()}
    original = torch.load('decisions/direct_0.pt', weights_only=True, map_location='cpu')['decisions']
    decisions = {k:plan(data, props, data['direct']) for k,(data,props) in inputs.items()}
    if any(not torch.equal(x,original[k][name]) for k,d in decisions.items() for name,x in d.items()):
        raise ValueError('different two-view direct baseline')
    rows = stack_rows([data for data,_ in inputs.values()])
    a.folder.mkdir(exist_ok=True,parents=True)
    manifest = []
    def publish_one(arm, seed, sha, weight, plans):
        if any(int(t['act'].bool().sum())!=BUDGET for t in plans.values()):
            raise ValueError('wrong allocation')
        path = a.folder/f'{arm}_{seed}.pt'
        atomic(dict(arm=arm,seed=seed,sha=sha,weight=weight,decisions=plans),path)
        diff = sum(int((v['act']!=original[k]['act']).sum()) for k,v in plans.items())
        manifest.append(dict(arm=arm, seed=seed, weight=weight, model_sha256=sha, windows=len(plans),
                             edits=len(plans)*BUDGET, changed_vs_direct=diff, decisions_sha256=file_sha(path)))
        print(arm,seed,weight,diff,flush=True)
    publish_one('direct',0,'',0.,decisions)
    for arm in ARMS+('dist_off',):
        for seed in SEEDS:
            net, weight, sha = load_model(arm,seed,cfg)
            expected = []
            for j in range(len(inputs)):
                features = tensor_map(lambda x:x[j], rows)
                expected.append(forecast(net, features, arm=='dist_off'))
            values = torch.stack(expected).cpu()
            labels = [(arm,weight)]
            if arm in ARMS:
                labels.append((arm+'_raw',1.))
            if arm=='distribution':
                labels.append(('dist_no_undo',weight))
            for label, w in labels:
                plans = {k:blend(data,props,values[j],w,label)
                         for j,(k,(data,props)) in enumerate(inputs.items())}
                publish_one(label, seed, sha, w, plans)
    if set(LABELS)!={(r['arm'],r['seed']) for r in manifest}:
        raise ValueError('missing decision set')
    publish(a.out, 'decisions', manifest)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/v3j/learn/exploratory'))
    p.add_argument('--folder', type=Path, default=Path('dist_decisions'))
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.03)
    seal(args)
