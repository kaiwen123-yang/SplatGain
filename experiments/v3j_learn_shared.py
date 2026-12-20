"""Exploratory full streams with direct support and learned shared-site actions."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile

import cv2
import numpy as np
import torch

from experiments.v3i_learn_stream import Ledger
from experiments.s9_report import save
from experiments.v3b_learn_run import score
from experiments.v3_map_seed import checkpoint
from experiments.v3h_learn_report import file_sha
from experiments.v3j_learn_cross import cross
from experiments.v3j_learn_infer import SEEDS, decide, model
from experiments.v3j_learn_stream import SCENES
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packet, sensor_stream, write_ready
from splatgain.v3j_learn import ACTIONS, BUDGET, prepare


@torch.no_grad()
def replay(scene, seed):
    net, digest = model(Path('.'),'joint',seed,'cuda')
    track = Path('tracks')/f'{scene}.csv'
    final = Path('maps')/scene/f'shared_{seed}'
    final.parent.mkdir(exist_ok=True,parents=True)
    key = dict(arm='shared', seed=seed, scene=scene, model=digest, track=file_sha(track),
               inference=file_sha(Path('experiments/v3j_learn_infer.py')),
               implementation=file_sha(Path('src/splatgain/v3j_learn.py')),
               cross=file_sha(Path('experiments/v3j_learn_cross.py')),
               stream=file_sha(Path(__file__)), device='cuda', budget=BUDGET)
    if final.exists():
        if json.loads((final/'done.json').read_text()) != key or not (final/'scores.csv').is_file():
            raise ValueError('stale or incomplete map')
        return
    stage = Path(tempfile.mkdtemp(dir=final.parent,prefix=final.name+'_'))
    trial, ledger = SeedMap(max_additions=3072), Ledger()
    old, events = None, []
    for i, frame in sensor_stream(Path('data'),scene,track,train=False):
        event = dict(index=i, integrated=int(frame is not None), sites=0, eligible=0, edits=0,
                     **{name:0 for name in ACTIONS}, changed_vs_direct=0, overlap=0, points=len(trial.counts))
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
                direct = decide('direct',None,data,props)
                learned = decide('joint',net,data,props)
                plan, _, swaps, replacements = cross(direct,learned,rev[:,9].bool(),BUDGET)
                act = plan['act']
                if (not torch.equal(act.bool(),direct['act'].bool())
                        or not torch.equal(act!=direct['act'],(act!=direct['act']) & learned['act'].bool())
                        or int((act!=direct['act']).sum()) != swaps):
                    raise ValueError('changed direct selection')
                trial, gather, stats = write_ready(trial, x, plan['points'], plan['logits'],
                                                   max_splits=0, compact=True)
                if (not np.array_equal(gather.numpy(), ids) or stats['edited'] != BUDGET
                        or stats['split'] or stats['drop']):
                    raise ValueError('unequal edits')
                ledger.restore(trial, ids, ids, x, SimpleNamespace(revoke=plan['revoke']))
                event.update(sites=len(act), eligible=int(rev[:, 9].sum()), edits=stats['edited'],
                             changed_vs_direct=swaps, overlap=BUDGET-replacements,
                             **{name:int((act == n+1).sum()) for n, name in enumerate(ACTIONS)})
            old = frame
            event['points'] = len(ids)
        events.append(event)
        if i % 320 == 0:
            print(scene, seed, i, len(trial.counts), flush=True)
    del net, ledger
    checkpoint(stage/'map.npz',trial)
    save(stage/'events.csv',events)
    save(stage/'sealed.csv', [dict(scene=scene, arm='shared', seed=seed, track_sha=key['track'],
                                   output_sha=trial.fingerprint, points=len(trial.counts),
                                   writes=trial.frames, planned=len(events))])
    opts = SimpleNamespace(root=Path('data'),scene=scene,arm='shared',track=track,folder=stage,
                           reference=Path('v3h_maps')/scene/'seed',device='cpu')
    score(opts,trial)
    (stage/'done.json').write_text(json.dumps(key))
    stage.rename(final)
    print('published',scene,seed,flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--slot',type=int,choices=range(4),required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.025)
    # Each slot finishes one job per seed. Distribute the three longer
    # room runs over different slots without dropping any pair.
    for offset,seed in enumerate(SEEDS):
        replay(SCENES[(a.slot-offset)%len(SCENES)],seed)
