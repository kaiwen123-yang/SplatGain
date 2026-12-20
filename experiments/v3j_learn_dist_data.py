"""Create posterior targets exclusively from the three original training sequences."""
from argparse import ArgumentParser
from pathlib import Path

import torch

from experiments.v3h_learn_report import file_sha
from experiments.v3h_learn_train import atomic, register
from experiments.v3i_learn_train import revise
from splatgain.v3h_learn import TRAIN
from splatgain.v3j_learn import prepare, view_effect
from splatgain.v3j_learn_distribution import encode


@torch.no_grad()
def run(scene):
    torch.set_num_threads(1)
    table, digest = register(Path('cache'))
    s = TRAIN.index(scene)
    source = Path('sources')/f'{scene}.pt'
    src = torch.load(source, weights_only=True, map_location='cpu')
    training = Path('training')/f'{scene}.pt'
    old = torch.load(training, weights_only=True, map_location='cpu')
    if (old['scene']!=scene or old['source']!=file_sha(source) or old['inputs']!=digest[s]
            or old['implementation'] != file_sha(Path('src/splatgain/v3j_learn.py'))):
        raise ValueError('different candidate generator')
    histograms = []
    for j, (i, record) in enumerate(zip(old['indices'], table[s], strict=True)):
        for level, mm in enumerate((0,15,40)):
            x, rev = revise(record['x'], src[i], i, mm/1000., s+1)
            data, props = prepare(x, rev)
            prior = old['items'][3*j+level]
            if any(not torch.equal(v, prior['features'][k]) for k,v in data.items()):
                raise ValueError('inputs changed')
            supervision = [view_effect(x['p'], props, v) for v in record['future'].values()]
            y = torch.stack([u[0] for u in supervision])
            visible = torch.stack([u[1] for u in supervision])
            w = visible.float()/visible.sum(0).clamp_min(1)
            if (not torch.allclose((y*w[...,None]).sum(0), prior['gain'], atol=1.e-5)
                    or not torch.equal(visible.any(0), prior['seen'])):
                raise ValueError('different future witnesses')
            histograms.append((encode(y)*w[...,None,None]).sum(0))
    folder = Path('histograms')
    folder.mkdir(exist_ok=True)
    atomic(dict(scene=scene, histogram=torch.stack(histograms), training=file_sha(training),
                builder=file_sha(Path(__file__)),
                distribution=file_sha(Path('src/splatgain/v3j_learn_distribution.py'))),
           folder/f'{scene}.pt')
    print('verified', scene, len(histograms))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--scene', choices=TRAIN, required=True)
    run(p.parse_args().scene)
