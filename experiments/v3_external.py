"""Independent GOFusion runs. Use synchronized registered TUM PNGs without transcoding."""
import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.spatial.transform import Rotation

from experiments.s0_external import configure, file_hash
from experiments.s8_external import align
from experiments.s8_trace_build import APP, REV
from splatgain.v3.tum import K, pairs, poses, role


@dataclass
class Grid:
    size = (480, 640)
    K = K


def export(root, out, tracking=None):
    packets, _ = pairs(root)
    if tracking is not None:
        # Already sealed independent RGB-D odometry. Never transfer the query trajectory.
        from splatgain.v3.tum import verify_track
        with tracking.open() as f:
            camera = verify_track(packets, list(csv.DictReader(f)))
    else:
        truth = poses(root, [p[0] for p in packets])
        origin = truth[packets[0][0]]
        camera = {i: np.linalg.solve(origin, truth[t]) for i, (t, _, _) in enumerate(packets) if t in truth}
    for stream in ('rgb0', 'depth0'):
        (out/stream/'data').mkdir(parents=True)
    for stream in ('cam0', 'cam1'):
        (out/stream).mkdir()
        (out/stream/'data').symlink_to('../rgb0/data', target_is_directory=True)
    images, poses_csv, ids = [], [], []
    for i, (t, _, line) in enumerate(packets):
        if i % 8 or role(i, 40) == 'query' or i not in camera:
            continue
        p = json.loads(line)
        name = f'm{len(ids):05}.png'
        stamp = round(t*1e9)
        for stream, key in (('rgb0', 'rgb'), ('depth0', 'depth')):
            (out/stream/'data'/name).symlink_to((root/p[key]).resolve(strict=True))
        images.append([stamp, name])
        T = camera[i]
        poses_csv.append([stamp, *T[:3, 3], *Rotation.from_matrix(T[:3, :3]).as_quat()])
        ids.append(i)
    for stream in ('cam0', 'cam1', 'rgb0', 'depth0', 'gt'):
        gt = stream == 'gt'
        with (out/('gt_trajectory.csv' if gt else stream+'/data.csv')).open('x') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['timestamp', 'px', 'py', 'pz', 'qx', 'qy', 'qz', 'qw'] if gt
                       else ['#timestamp [ns]', 'filename'])
            w.writerows(poses_csv if gt else images)
    return ids, poses_csv


def trial(install, binary, folder, corrected, supervision, ids, target, refine=False, *,
          map_only=False, runner=subprocess.run):
    folder.mkdir()
    config = folder/'config'
    configure(install/'src/GOFusion/config/tum_rgbd', config, Grid, supervision, refine)
    # S0 wrote millimetres. Here preserve the 16-bit source and the original clip limits.
    se = config/'se2.yaml'
    se.write_text(se.read_text().replace('depth_scaling_factor: 0.001', 'depth_scaling_factor: 0.0002')
                  .replace('near_plane: 0.12', 'near_plane: 0.4').replace('far_plane: 8.0', 'far_plane: 10'))
    if 'depth_scaling_factor: 0.0002' not in se.read_text():
        raise ValueError('depth factor')
    if map_only:
        # Skip auxiliary exports in paired build timing. Keep final Gaussian optimization.
        for path,keys in [(config/'okvis2.yaml',('save_rendered_rgb',)),
                          (se,('write_mesh_output','gs_save_fisher','gs_show_preview'))]:
            text=path.read_text()
            for key in keys:
                if text.count(key+': true')!=1:
                    raise ValueError('unexpected export flag '+key)
                text=text.replace(key+': true',key+': false')
            path.write_text(text)
    digest = {p.name: file_hash(p) for p in sorted(config.iterdir())}
    cmd = [str(binary), '--gt-poses', '--headless', str(config/'okvis2.yaml'),
           str(se), str(folder.parent/'mav0'), str(folder)]
    started = time.monotonic()
    with (folder/'run.log').open('xb') as log:
        runner(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True,
               env=dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                        OPENCV_LOG_LEVEL='ERROR', GLOG_logtostderr='1'))
    elapsed = time.monotonic()-started
    summary, = folder.glob('*run_summary.csv')
    with summary.open() as f:
        result, = csv.DictReader(f)
    trace = (folder/'run.log').read_text(errors='replace')
    if (int(result['final_global_gaussian_count'])<=0 or 'GS integration failed' in trace
            or 'GS finalization reported failure' in trace):
        raise ValueError('GOFusion failed to build a valid Gaussian map')
    with (folder/'gt_trajectory.csv-gs.csv').open() as f:
        returned = list(csv.reader(f))[1:]
    stamps = [r[0] for r in target]
    if stamps != [int(r[0]) for r in returned]:
        raise ValueError('pose stream')
    a, b = [np.array([r[1:8] for r in table], float) for table in (target, returned)]
    dq = np.minimum(np.linalg.norm(a[:, 3:]-b[:, 3:], axis=1), np.linalg.norm(a[:, 3:]+b[:, 3:], axis=1))
    if not np.isfinite(b).all() or max(np.max(abs(a[:, :3]-b[:, :3])), max(dq)) > 1e-4:
        raise ValueError('pose mismatch')
    count = int(result['save_iteration_frames'])
    extra = {}
    if corrected:
        used, lost = align(stamps, trace, count)
        extra = dict(integrated_ids=[ids[i] for i in used], dropped_ids=[ids[i] for i in lost],
                     reopened=trace.count('SG3 REOPEN'))
    ply, = (folder/'gs/merged').glob('iteration_*/point_cloud.ply')
    return dict(status='ok', source=REV, binary=file_hash(binary), config=digest, refine=refine,
                ids=ids, integrated=count, points=int(result['final_global_gaussian_count']),
                wall_s=elapsed, ply=file_hash(ply), **extra)


def main(a):
    source = a.install/'src/GOFusion'
    def git(*cmd):
        return subprocess.check_output(['git', '-C', str(source), *cmd], text=True).strip()
    if git('rev-parse', 'HEAD') != REV or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('requires unmodified GOFusion checkout')
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    ids, target = export(a.root, out/'mav0', a.track)
    failures = 0
    versions = [('original', a.install/'build'/APP), ('complete', a.corrected/APP)]
    if a.reopen_only:
        versions = [('reopen', a.corrected/APP)]
    for kind, binary in versions:
        for mode in ('rgb', 'dn'):
            name = kind+'_'+mode
            try:
                receipt = trial(a.install, binary.resolve(), out/name, kind != 'original', mode, ids, target, a.refine)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                receipt = dict(status='failed', error=type(exc).__name__, ids=ids)
                failures += 1
            receipt.update(scene=a.root.name, mode=name, poses='tracked' if a.track else 'supplied')
            (out/(name+'.json')).write_text(json.dumps(receipt, indent=2)+'\n')
            print(name, receipt['status'], receipt.get('integrated'), flush=True)
    return int(failures > 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for param in ['root', 'install', 'corrected', 'output']:
        parser.add_argument('--'+param, type=Path, required=True)
    parser.add_argument('--track', type=Path)
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--reopen-only', action='store_true', help='separate diagnostic binary')
    raise SystemExit(main(parser.parse_args()))
