"""Indoor RGB-D autonomous run. Only the isolated PNG tree is read.

Build v3f_accum.cu into a local shared object for a single CUDA device.
Use the original SeedMap math on the rows selected by the GPU. The map has
fixed associations for historical anchor revisions and no structural edits.
"""
import argparse
import csv
import ctypes as ct
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from experiments.s7_cross import low
from splatgain.real.sequence import Frame
from splatgain.seedmap import SeedMap, Gaussians
from splatgain.stream import SensorFrame
from splatgain.odometry import Observation, transform, xyz
from splatgain.v3_track import sample
from splatgain.v3_map import Keyframes, WindowAdam, evidence, schedule
from splatgain.v3b_track import Frontend


def manifest(root):
    with (root/'list.csv').open() as f:
        rows = list(csv.DictReader(f))
    if not rows or set(rows[0]) != {'id', 't', 'd', 'map', 'valid', 'sha'}:
        raise ValueError('need a sensor-only manifest')
    if [int(r['id']) for r in rows] != [i for i in range(10204) if i % 8 != 4]:
        raise ValueError('wrong tracking stream')
    for r in rows:
        if int(r['map']) != int(int(r['id']) % 8 in (0, 3, 6)):
            raise ValueError('wrong write schedule')
    for k in ('t', 'd'):
        if not np.all(np.diff([int(r[k]) for r in rows]) > 0):
            raise ValueError('nonmonotone clock')
    return {int(r['id']): int(r['t']) for r in rows}


class Clip:
    def __init__(self, root):
        self.root = root
        self.times = manifest(root)
        self.K = np.load(root/'K.npy', allow_pickle=False)
        if self.K.shape != (3, 3) or self.K.dtype != np.float64:
            raise ValueError('bad calibration')

    def depth(self, k):
        if k not in self.times:
            raise ValueError('not a sensor frame')
        z = cv2.imread(str(self.root/'depth'/f'{k:05}.png'), -1)
        if z is None or z.dtype != np.uint16 or z.shape != (480, 640):
            raise ValueError('missing depth')
        return z.astype('f')/1000

    def sensor(self, k):
        t = self.times[k]
        x = cv2.imread(str(self.root/'rgb'/f'{k:05}.png'), cv2.IMREAD_COLOR)
        if x is None or x.shape != (480, 640, 3):
            raise ValueError('missing color')
        return SensorFrame(str(k), t*1.e-9, self.K.copy(),
                           cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype('f')/255., self.depth(k))


def view(f, T):
    return Frame(f.uid, f.time, f.K, T.copy(), f.rgb, f.depth)


def update_support(local, T, old, counts):
    return (transform(local, T)-transform(local, old))/counts[:, None]


class Stream:
    """Flat UID == permanent row. Track just the reversible anchor supports."""
    def __init__(self, capacity, lib):
        self.n = self.frames = 0
        self.last = -np.inf
        self.history = {}
        self.store = {k: torch.empty((capacity,)+x.shape[1:], dtype=x.dtype)
                      for k, x in vars(SeedMap().field).items()}
        self.counts = np.empty(capacity, np.int64)
        self.gpu = torch.empty((capacity, 3), device='cuda', dtype=torch.float32)
        self.hits = torch.empty(capacity, device='cuda', dtype=torch.int32)
        self.lib = ct.CDLL(str(Path(lib).resolve()))
        p, i = ct.c_void_p, ct.c_int
        self.lib.match.argtypes = [p, i, p, p, i, i, p, p]
        self.lib.feedback_ids.argtypes = [p, p, i, p, p, p]

    def model(self, sel=None):
        m = SeedMap(max_additions=3072)
        m.frames, m.last_time = self.frames, self.last
        if sel is None:
            sel = slice(self.n)
        m.counts = self.counts[sel]
        m.field = Gaussians(**{k: v[sel] for k, v in self.store.items()})
        return m

    def pick(self, T, K, depth=None):
        if not self.n:
            return np.empty(0, np.int64)
        if depth is None and self.frames < 2:
            return np.arange(self.n)
        if T.shape != (4, 4) or K.shape != (3, 3) or not np.isfinite(T).all():
            raise ValueError('invalid projection inputs')
        p = torch.as_tensor(np.r_[T[:3].ravel(), K[0,0], K[1,1], K[0,2], K[1,2]],
                            dtype=torch.float64, device='cuda')
        buf = torch.full((19200,), -1, dtype=torch.long, device='cuda')
        out = torch.full((19200,), 2**31-1, dtype=torch.int32, device='cuda')
        if depth is None:
            rc = self.lib.feedback_ids(self.gpu.data_ptr(), self.hits.data_ptr(), self.n,
                                       p.data_ptr(), buf.data_ptr(), out.data_ptr())
        else:
            if depth.shape != (120, 160):
                raise ValueError('expected VGA decimated by four')
            z = torch.as_tensor(np.ascontiguousarray(depth), device='cuda', dtype=torch.float32)
            rc = self.lib.match(self.gpu.data_ptr(), self.n, z.data_ptr(), p.data_ptr(),
                                160, 120, buf.data_ptr(), out.data_ptr())
        if rc:
            raise RuntimeError('GPU selection failure')
        a = out.cpu().numpy()
        return np.sort(a[a < 2**31-1].astype(np.int64))

    def refresh(self, rows):
        j = torch.as_tensor(rows, device='cuda')
        self.gpu[j] = self.store['center'][rows].cuda()
        self.hits[j] = torch.as_tensor(self.counts[rows], dtype=torch.int32, device='cuda')

    def feedback_subset(self, obs, pose):
        if obs.z.shape != (480, 640):
            raise ValueError('expected VGA')
        return self.model(self.pick(pose, obs.K))

    def integrate(self, k, f):
        sel = self.pick(f.pose, f.K, f.depth)
        if self.n and not len(sel):
            sel = np.array([0], np.int64)  # keep the non-initial insertion quota
        # Remap to local IDs before the constructor checks uniqueness.
        m = SeedMap(max_additions=3072)
        m.counts = self.counts[sel]
        m.last_time = self.last
        m.frames = self.frames
        m.field = Gaussians(**{k: torch.arange(len(sel)) if k == 'ids' else v[sel]
                               for k, v in self.store.items()})
        trace = []
        stats = m.update(f, association=lambda *x: trace.append(x))
        matched, pixels, added = trace[0]
        nn = self.n+len(added)
        if nn > len(self.counts):
            raise ValueError('insertion budget exceeded')
        for key in ('center', 'rgb'):
            self.store[key][sel] = getattr(m.field, key)[:len(sel)]
        for key, tensor in self.store.items():
            tensor[self.n:nn] = (torch.arange(self.n, nn) if key == 'ids'
                                 else getattr(m.field, key)[len(sel):])
        self.counts[sel] = m.counts[:len(sel)]
        self.counts[self.n:nn] = m.counts[len(sel):]
        born = np.arange(self.n, nn)
        support_ids = np.r_[sel[matched], born]
        if k % 8 == 0:
            self.history = {j: rec for j, rec in self.history.items() if j >= k-128}
            y, x = np.unravel_index(np.r_[pixels, added], f.depth.shape)
            points = xyz(np.c_[x, y], f.depth[y, x], f.K)
            self.history[k] = (f.pose.copy(), born, support_ids, points)
        self.refresh(support_ids)
        self.n, self.frames, self.last = nn, self.frames+1, f.time
        return stats

    def revise(self, updates):
        for j in sorted(updates):
            T = updates[j]
            old, born, members, local = self.history[j]
            axes = self.store['orientation'].numpy()
            axes[born] = (T @ np.linalg.inv(old))[:3, :3] @ axes[born]
            self.store['center'].numpy()[members] += update_support(local, T, old, self.counts[members])
            self.refresh(members)
            self.history[j] = (T.copy(), born, members, local)


def d5(clip, poses, counts, model, out, *, fixed_steps=None):
    """D5 with CPU storage, tiled evidence and up to three cameras per step."""
    use = list(poses)
    params = {k: v.to('cuda', copy=True) for k, v in vars(model.field).items()
              if k not in ('orientation', 'ids')}
    params['quat'] = torch.empty((len(model.counts), 4), device='cuda')
    for j in range(0, len(model.counts), 250000):
        q = Rotation.from_matrix(model.field.orientation[j:j+250000].numpy()).as_quat()
        params['quat'][j:j+len(q)] = torch.from_numpy(q[:, [3, 0, 1, 2]].copy())
    acc = None
    for j in range(0, len(use), 64):
        idx = use[j:j+64]
        def gpu(a):
            return torch.as_tensor(a, dtype=torch.float32, device='cuda')
        window = Keyframes(gpu(np.stack([clip.K]*len(idx))),
                           gpu(np.linalg.inv([poses[i] for i in idx])), None,
                           gpu(np.stack([clip.depth(i) for i in idx])), idx)
        ev = evidence(params['center'], window)
        if acc is None:
            acc = ev
        else:
            for key in ('support', 'free', 'occluded', 'boundary'):
                getattr(acc, key).add_(getattr(ev, key))
            acc.recent = ev.recent
        if j % 256 == 0:
            print('evidence', j, len(use), flush=True)
    fake = [SimpleNamespace(pose=poses[i], depth=np.broadcast_to(np.uint8(1), counts[i])) for i in use]
    if fixed_steps is None:
        batches = [[use[i] for i in ids] for ids in schedule(fake, 32)]
    else:
        steps = np.asarray(fixed_steps)
        if (steps.shape != (32, 3) or steps.dtype.kind not in 'iu' or
                len(np.unique(steps)) != 96 or not set(steps.ravel()) <= set(use)):
            raise ValueError('incompatible frozen D5 step list')
        batches = steps.tolist()
    opt = WindowAdam(params, 5, acc)
    for j, ids in enumerate(batches):
        w = Keyframes.from_frames([view(clip.sensor(i), poses[i]) for i in sorted(ids)])
        loss = float(opt.step(w.sample([list(w.uid).index(i) for i in ids])))
        if not np.isfinite(loss):
            raise ValueError('bad update')
        print('D5', j+1, loss, flush=True)
    values = {k: v.detach().cpu().numpy() for k, v in params.items()}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError('invalid final map')
    with (out/'D5.npz').open('xb') as f:
        np.savez(f, **values, counts=model.counts, steps=np.asarray(batches))


def run(clip, lib, out, *, retry=False):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    torch.set_num_threads(1)
    start = perf_counter()
    front = Frontend(mode='full', horizon=16, capacity=160, loop_stride=16)
    if retry:
        from splatgain.v3f_retry import RetryTracker
        front.tracker = RetryTracker()
    state = Stream(19200+3827*3072, lib)
    rows, poses, counts = [], {}, {}
    with (out/'issued.csv').open('x') as f:
        writer = csv.writer(f)
        writer.writerow(['id','ns','T_wc','status','recovery','loop','revisions','map_rays',
                         'map_accepted','write','points','elapsed_ms'])
        for j, (i, ns) in enumerate(clip.times.items()):
            t0 = perf_counter()
            packet = clip.sensor(i)
            if i % 8 == 0 and state.n:
                # map_cloud is queried with its own refined prior inside register_window.
                front.attach_map(state)
            T, changes, info = front.push(i, packet)
            if T is None and retry:
                missed = Observation.from_rgbd(packet.time,packet.K,packet.rgb,packet.depth)
                if front.tracker.coast(missed, front.gap):
                    info['status'] = 'missing_coast'
            if T is not None and i % 8 == 5:
                # +4 belongs to the held set. +5 is the following non-write sensor.
                _, obs, check_pose = front.history[-1]
                front.check = sample(obs, check_pose, i)
            write = T is not None and i % 8 in (0, 3, 6)
            if write:
                if any(k >= i or k not in poses for k in changes):
                    raise ValueError('unregistered revision')
                state.revise(changes)
                poses.update(changes)
                poses[i] = T.copy()
                counts[i] = int(np.count_nonzero(packet.depth))
                state.integrate(i, low(view(packet, T), T))
            row = [i, ns, json.dumps(T.tolist()) if T is not None else '', info['status'],
                   info['recovery'], info['loop'], len(changes), info['map_rays'],
                   info['map_accepted'], int(write), state.n, (perf_counter()-t0)*1e3]
            rows.append(row)
            writer.writerow(row)
            if j % 100 == 0:
                f.flush()
                print(j, i, len(poses), state.n, info['status'], perf_counter()-start, flush=True)
    with (out/'corrected.csv').open('x') as f:
        writer = csv.writer(f)
        writer.writerow(['id','ns','T_wc'])
        for i, ns, pose, *_ in rows:
            writer.writerow([i,ns,json.dumps(poses[i].tolist()) if i in poses else pose])
    print('stream', len(rows), state.frames, state.n, perf_counter()-start, flush=True)
    model = state.model()
    model.save(out/'D0.npz')
    d5(clip, poses, counts, model, out)
    print('complete', len(poses), state.n, perf_counter()-start, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--lib', type=Path, required=True)
    p.add_argument('--retry', action='store_true', help='extra short-gap RGB-D fit after rejection')
    a = p.parse_args()
    run(Clip(a.root), a.lib, a.out, retry=a.retry)
