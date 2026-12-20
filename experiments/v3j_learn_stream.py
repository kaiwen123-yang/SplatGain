"""Persistent edits from empty fr1 maps; query pixels opened only after sealing."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile

import cv2
import numpy as np
import torch

from experiments.s9_report import save
from experiments.v3_map_seed import checkpoint
from experiments.v3b_learn_run import score
from experiments.v3h_learn_report import file_sha
from experiments.v3i_learn_stream import Ledger
from experiments.v3j_learn_infer import LABELS, decide, model
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packet, sensor_stream, write_ready
from splatgain.v3j_learn import ACTIONS, BUDGET, prepare


SCENES = ('1_room', '1_desk', '1_xyz', '1_desk2')


def jobs():
    # Interleave long and short streams. Each process owns disjoint results.
    order = ('direct','joint','independent','disable_exchange','plain','mlp','myopic',
             'no_witness','disable_undo','consensus','direct_no_undo','expand')
    return [(scene, arm, seed) for label in order for arm, seed in LABELS
            if arm==label for scene in SCENES]


@torch.no_grad()
def replay(a, scene, arm, seed):
    track = a.root/'tracks'/f'{scene}.csv'
    final = a.out/scene/f'{arm}_{seed}'
    final.parent.mkdir(exist_ok=True, parents=True)
    net, digest = model(a.root, arm, seed, a.device)
    key = dict(arm=arm, seed=seed, scene=scene, model=digest, track=file_sha(track),
               inference=file_sha(Path('experiments/v3j_learn_infer.py')),
               implementation=file_sha(Path('src/splatgain/v3j_learn.py')),
               stream=file_sha(Path(__file__)), device=a.device, budget=BUDGET)
    if final.exists():
        if (json.loads((final/'done.json').read_text()) != key
                or not all((final/f).exists() for f in ('events.csv','sealed.csv','map.npz','scores.csv'))):
            raise ValueError('incomplete or stale map')
        return
    stage = Path(tempfile.mkdtemp(dir=final.parent, prefix=final.name+'_'))
    stream = sensor_stream(a.root/'data', scene, track, train=False)
    old, events = None, []
    trial, ledger = SeedMap(max_additions=3072), Ledger()
    for i, frame in stream:
        event = dict(index=i, integrated=int(frame is not None), sites=0, eligible=0, edits=0,
                     **{key:0 for key in ACTIONS}, changed_vs_direct=0, points=len(trial.counts))
        if frame is not None:
            before = copy(trial)
            trial.update(frame)
            ids = np.arange(len(trial.counts))
            changed = np.flatnonzero(trial.counts[:len(before.counts)] != before.counts)
            ledger.record(before, trial, changed, ids, len(ids))
            if old is not None:
                x = packet(before, trial, frame, old, sites=204)
                rev = ledger.revisions(trial, ids, x)
                data, props = prepare(x, rev)
                plan = decide(arm, net, data, props)
                ref = decide('direct', None, data, props)
                act = plan['act']
                trial, gather, stats = write_ready(trial, x, plan['points'], plan['logits'],
                                                   max_splits=0, compact=True)
                if (not np.array_equal(gather.numpy(), ids) or stats['edited'] != BUDGET
                        or stats['split'] or stats['drop'] or not rev[plan['revoke'], 9].bool().all()):
                    raise ValueError('stale source or unequal allocation')
                ledger.restore(trial, ids, ids, x, SimpleNamespace(revoke=plan['revoke']))
                event.update(sites=len(act), eligible=int(rev[:, 9].sum()), edits=stats['edited'],
                             changed_vs_direct=int((act != ref['act']).sum()),
                             **{name:int((act == n+1).sum()) for n, name in enumerate(ACTIONS)})
            old = frame
            event['points'] = len(ids)
        events.append(event)
        if i % 320 == 0:
            print(scene, arm, seed, i, event['points'], flush=True)
    del net, ledger
    checkpoint(stage/'map.npz', trial)
    save(stage/'events.csv', events)
    save(stage/'sealed.csv', [dict(scene=scene, arm=arm, seed=seed, track_sha=key['track'],
                                   output_sha=trial.fingerprint, points=len(trial.counts),
                                   writes=trial.frames, planned=len(events))])
    # The reference map is only used to report paired statistics on common rays.
    opts = SimpleNamespace(root=a.root/'data', scene=scene, arm=arm, track=track, folder=stage,
                           reference=a.root/'v3h_maps'/scene/'seed', device='cpu')
    score(opts, trial)
    (stage/'done.json').write_text(json.dumps(key))
    stage.rename(final)
    print('published', scene, arm, seed, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, default=Path('maps'))
    p.add_argument('--slot', type=int, required=True)
    p.add_argument('--slots', type=int, default=8)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    a = p.parse_args()
    if not 0 <= a.slot < a.slots:
        p.error('invalid worker index')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if a.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.025)
    for job in jobs()[a.slot::a.slots]:
        replay(a, *job)
