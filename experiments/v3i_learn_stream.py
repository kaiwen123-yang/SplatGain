"""Persistent source rollback on original v3h tracks, scored after the last write."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile

import cv2
import numpy as np
import torch

from splatgain.v3i_learn import load
from splatgain.seedmap import SeedMap
from splatgain.v3_learn_data import packet, sensor_stream, write
from splatgain.v3b_learn import DelayBuffer
from experiments.v3b_learn_run import lineage, score
from experiments.v3_map_seed import checkpoint
from experiments.s9_report import save, read


SCENES = ('1_desk', '1_xyz', '1_room', '1_desk2')
ARMS = ('joint', 'diag', 'no_source')


class Ledger:
    """One reversible real fusion per permanent ID. Never undo over a later edit."""
    def __init__(self):
        self.store = torch.empty(0, 12)
        self.active = torch.empty(0, dtype=torch.bool)

    def record(self, before, after, changed, ids, allocated):
        if allocated > len(self.active):
            spare = max(allocated, 2*len(self.active), 32768)-len(self.active)
            self.store = torch.cat((self.store, torch.zeros(spare, 12)))
            self.active = torch.cat((self.active, torch.zeros(spare, dtype=torch.bool)))
        uid = ids[changed]
        self.store[uid] = torch.cat((before.field.center[changed], before.field.rgb[changed],
                                     after.field.center[changed], after.field.rgb[changed]), 1)
        self.active[uid] = True

    def revisions(self, model, ids, x):
        rows = x['ids'].numpy()
        uid = ids[rows]
        current = torch.cat((x['p'][:, :3], x['p'][:, 16:]), 1)
        valid = self.active[uid] & (self.store[uid, 6:] == current).all(1)
        counts = torch.from_numpy(model.counts[rows])
        valid &= counts > 1
        rev = current.new_zeros(len(current), 12)
        rev[:, 3:9] = (self.store[uid, :6]-current)*valid[:, None]
        rev[:, 9] = valid
        rev[:, 11] = valid/counts.float()
        return rev

    def restore(self, model, ids, fresh, x, out):
        old = ids[x['ids'][out.revoke].numpy()]
        if not len(old):
            return
        rows = np.searchsorted(fresh, old)
        if not np.array_equal(fresh[rows], old) or not self.active[old].all():
            raise ValueError('revoke did not survive')
        value = torch.cat((model.field.center[rows], model.field.rgb[rows]), 1)
        saved = self.store[old, :6]
        if not torch.allclose(value, saved, atol=1.e-6, rtol=1.e-6):
            raise ValueError('wrong inverse')
        model.field.center[rows] = saved[:, :3]
        model.field.rgb[rows] = saved[:, 3:]
        model.counts[rows] -= 1
        if (model.counts[rows] < 1).any():
            raise ValueError('invalid source count')
        self.active[old] = False


@torch.no_grad()
def replay(job):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root, reference, fit, folder, scene, arm, seed = job
    path = fit/f'{arm}_{seed}'/'model.pt'
    track = root/'tracks'/f'{scene}.csv'
    final = folder/scene/f'{arm}_{seed}'
    final.parent.mkdir(exist_ok=True, parents=True)
    key = dict(arm=arm, scene=scene, seed=seed, policy='evidence',
               track=sha256(track.read_bytes()).hexdigest(), model=sha256(path.read_bytes()).hexdigest())
    if final.exists():
        if (json.loads((final/'done.json').read_text()) != key or not (final/'map.npz').exists()
                or not (final/'scores.csv').exists()):
            raise ValueError('stale output')
        return final
    stage = Path(tempfile.mkdtemp(dir=final.parent, prefix=final.name+'_'))
    args = SimpleNamespace(root=root/'data', scene=scene, arm=arm, track=track, device='cpu',
                           folder=stage, reference=reference/scene/'seed')
    net, route, tokens = load(path, 'cpu')
    if (net.seed, net.label, tokens) != (seed, arm, 1024):
        raise ValueError('unexpected checkpoint')
    events, ids = [], np.array([], dtype=np.int64)
    model, buffer, ledger = SeedMap(max_additions=3072), DelayBuffer(max_splits=16), Ledger()
    next_id, old = 0, None
    for i, frame in sensor_stream(args.root, scene, track, train=False):
        event = dict(index=i, integrated=int(frame is not None), sites=0, keep=0, edited=0,
                     drop=0, split=0, rejected_birth=0, accepted=0, withdrawn=0, accepted_splits=0,
                     pending=0, stale=0, eligible=0, revoked=0, requested_wait=0, points=len(ids))
        if frame is not None:
            if buffer.items is not None:
                model, gather, stats = buffer.review(model, ids, frame, 0)
                ids, next_id = lineage(ids, gather, next_id)
                for k in ('accepted','withdrawn','accepted_splits','pending','stale'):
                    event[k] = stats[k]
            trial = copy(model)
            update = trial.update(frame)
            matched = np.flatnonzero(trial.counts[:len(ids)] != model.counts)
            ids = np.r_[ids, np.arange(next_id, next_id+update['added'], dtype=np.int64)]
            next_id += update['added']
            ledger.record(model, trial, matched, ids, next_id)
            if old is not None:
                x = packet(model, trial, frame, old, sites=204)
                rev = ledger.revisions(trial, ids, x)
                out = net(x, tokens, route, revision=rev, policy='evidence')
                event.update(sites=len(rev), eligible=int(rev[:, 9].sum()), revoked=int(out.revoke.sum()),
                             requested_wait=int(out.defer.sum()))
                trial, gather, stats = write(trial, x, out, max_splits=16-event['accepted_splits'])
                event.update(stats)
                fresh, next_id = lineage(ids, gather, next_id)
                ledger.restore(trial, ids, fresh, x, out)
                buffer.record(ids, fresh, x, out, gather, 0)
                ids = fresh
            model, old = trial, frame
            event['points'] = len(ids)
            if (len(model.counts) != len(ids) or np.any(np.diff(ids)<=0) or
                    event['split']+event['accepted_splits']>16 or event['revoked']>event['edited']):
                raise ValueError('invalid map update')
        events.append(event)
        if i%240 == 0:
            print(scene, arm, seed, i, len(ids), flush=True)
    checkpoint(stage/'map.npz', model)
    np.save(stage/'uid.npy', ids)
    save(stage/'events.csv', events)
    save(stage/'sealed.csv', [dict(scene=scene, arm=arm, seed=seed, track_sha=key['track'],
                                   output_sha=model.fingerprint, points=len(ids), writes=model.frames,
                                   planned=len(events), pending_tail=buffer.expire())])
    # Never let the full-image scorer or the reference map affect the estimator.
    del net, ledger
    score(args, model)
    rows = read(stage/'scores.csv')
    if (not rows or len(rows)%2 or any(r['scored']!='1' for r in rows) or
            len({(r['readout'],r['index']) for r in rows}) != len(rows)):
        raise ValueError('missing query')
    (stage/'done.json').write_text(json.dumps(key))
    stage.rename(final)
    return final


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--fit', type=Path, default=Path('fit'))
    p.add_argument('--out', type=Path, default=Path('maps'))
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    jobs = [(a.root, a.reference, a.fit, a.out, scene, arm, seed)
            for group in (SCENES[:2], SCENES[2:]) for seed in (11,29,47)
            for scene in group for arm in ARMS]
    with ProcessPoolExecutor(a.workers) as pool:
        tasks = [pool.submit(replay, job) for job in jobs]
        for task in as_completed(tasks):
            print('ready', task.result(), flush=True)
