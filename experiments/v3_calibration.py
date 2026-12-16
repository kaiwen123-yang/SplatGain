"""Offline scale and shutter-time interventions. No changes to the sensor loader."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from experiments.s1_scale_check import direction, pairs
from experiments.s1_video_audit import CLIPS
from experiments.s7_cross import low
from experiments.v3_bench import save, setup
from experiments.v3_map_seed import arrays
from splatgain.real import bonn as b
from splatgain.real.sequence import Sequence
from splatgain.real.metrics import _edges
from splatgain.stream import RGBDStream, SensorFrame
from splatgain.seedmap import SeedMap
from splatgain.tiled import Tiled
from splatgain.v3.metrics import image_scores, pool

MULTIPLIERS = (1., .25, .256)


def rel(origin, T, scale):
    p = np.linalg.solve(origin, T)
    p[:3, 3] *= scale
    return p


def vista(path, engine):
    seq = Sequence(path/'sequence.json', 1)
    if any(r['depth_scale'] != 1000 for r in seq.maps) or any(r['reference_scale'] != 256 for r in seq.queries):
        raise ValueError('unexpected depth units')
    frames = seq.mapping()
    origin = frames[0].pose
    stream = RGBDStream(stride=4, max_additions=3072)
    cv2.setRNGSeed(0)
    for f in frames:
        stream.push(SensorFrame(f.uid, f.time, f.K, f.rgb, f.depth))
    saved = stream.mapper.fingerprint
    errors = [direction(frames[i], frames[j], MULTIPLIERS)['errors']
              for pair in pairs(len(frames)) for i, j in (pair, pair[::-1])]
    common = np.concatenate(errors, axis=1)
    for k, factor in enumerate(MULTIPLIERS):
        m = SeedMap(max_additions=3072)
        for f in frames:
            m.update(low(f, rel(origin, f.pose, factor)))
        for branch, model in [('supplied', m), ('fixed_rgbd', stream.mapper)]:
            rows = []
            for q in seq.scoring():
                pose = rel(origin, q.pose, factor)
                im = engine(arrays(model), q.K, pose, q.size)[0]
                rows.append(dict(points=len(model.counts), status='ok',
                                 **image_scores(im[..., 5], im[..., :3], q)))
            yield dict(scene=seq.name, branch=branch, scale=factor, digest=model.fingerprint,
                       writes=model.frames, attempted=len(frames), map_common=common.shape[1],
                       pair_depth_mm=common[k, :, 1].mean(), pair_rgb_255=common[k, :, 0].mean(),
                       **pool(rows))
        if stream.mapper.fingerprint != saved:
            raise ValueError('RGB-D map changed during reference intervention')


def project(code, rays, relative, scale):
    ok = (code > 0) & (code < 65535)
    xyz = rays[ok] * (code[ok, None] * (scale/5000.))
    out = np.full(code.shape, np.inf, np.float32)
    b.splat_z(out, xyz @ relative[:3, :3].T + relative[:3, 3])
    out[~np.isfinite(out)] = 0
    return out


def scan_check(path, frames):
    buffers = [np.full((480, 640), np.inf, np.float32) for _ in frames]
    matrices = [np.asarray(r['T_wc']) for r in frames]
    for block in b.scan_blocks(path/'scan.xyz.f32'):
        for T, out in zip(matrices, buffers):
            b.splat_z(out, (block-T[:3, 3].astype('f')) @ T[:3, :3].astype('f'), b.K.astype('f'))
    for row, out in zip(frames, buffers):
        out[~np.isfinite(out)] = 0
        old = np.load(path/row['reference'])
        yield dict(frame=row['id'], count=b.COUNT, hash=hashlib.sha256(out.tobytes()).hexdigest(),
                   archived=hashlib.sha256(old.tobytes()).hexdigest(), changed=int((old != out).sum()),
                   support_delta=int((out > 0).sum()-(old > 0).sum()),
                   more_than_mm=int((np.abs(out-old) > .001).sum()))


def bonn(path):
    raw = path/'static_close_far'
    gt = np.loadtxt(raw/'groundtruth.txt')
    times, files = b._images(raw, 'depth')
    rays = b._depth_rays()
    frames = json.loads((path/'sequence.json').read_text())['frames']
    for f in frames:
        if f['role'] != 'query':
            continue
        t = f['timestamp']
        j = int(abs(times-t).argmin())
        code = cv2.imread(str(raw/files[j]), -1)
        if abs(times[j]-t) >= .02 or code is None or code.dtype != np.uint16:
            raise ValueError('missing synchronized query depth')
        ref = np.load(path/f['reference'])
        edge = _edges(ref, ref > 0, .10)
        r = np.linalg.solve(np.asarray(f['T_wc']), b.camera_pose(gt, times[j]))
        versions = {(scale, mode): project(code, rays, T, scale)
                    for scale in (1., b.SCALE) for mode, T in [('none', np.eye(4)), ('mocap', r)]}
        use = (ref > 0) & np.logical_and.reduce([v > 0 for v in versions.values()])
        for (scale, mode), z in versions.items():
            for region, mask in [('all', use), ('edge', use & edge), ('interior', use & ~edge)]:
                err = z[mask]-ref[mask]
                yield dict(frame=f['id'], scale=scale, align=mode, region=region,
                           offset_ms=(times[j]-t)*1000, common=len(err),
                           sensor_valid=int((z > 0).sum()), scan_valid=int((ref > 0).sum()),
                           bias_mm=1000*float(err.mean(dtype=float)), mae_mm=1000*np.abs(err).mean(dtype=float),
                           median_mm=1000*np.median(abs(err)), p95_mm=1000*np.percentile(abs(err), 95),
                           near=int((err < -.10).sum()), far=int((err > .10).sum()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=Path('work'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cpu')
    p.add_argument('task', choices=['bonn', 'scan', 'vista'])
    a = p.parse_args()
    setup()
    path = a.work/'real/bonn'
    if a.task == 'bonn':
        rows = list(bonn(path))
    elif a.task == 'scan':
        items = json.loads((path/'sequence.json').read_text())['frames']
        rows = list(scan_check(path, [r for r in items if r['role'] == 'query']))
    else:
        render = Tiled(a.device)
        rows = [r for key, folder in CLIPS.items() if key != 'bonn' for r in vista(a.work/folder, render)]
    save(a.output, rows)
    print(a.task, len(rows))
