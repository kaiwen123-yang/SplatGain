"""Score all sealed graphs with the identical v3f held-out pairs and camera gaps."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import cv2
import numpy as np

from experiments.v3f_paths import query_cameras
from experiments.v3f_revisit import features, choose, pair_windows
from experiments.v3g_graph import read
from splatgain.odometry import transform


def ate(p, ref):
    a, b = p-p.mean(0), ref-ref.mean(0)
    u, _, v = np.linalg.svd(a.T@b)
    if np.linalg.det(u@v)<0:
        u[:,-1] *= -1.
    return np.sqrt(np.sum((a@u@v-b)**2, axis=1).mean())


def run(frozen, capture, build, original, out):
    cv2.setNumThreads(1)
    records = read(frozen/'frozen.csv')
    jobs = list(pair_windows())
    keys = sorted({v for _,i,js in jobs for v in [i]+js})
    if any(i%8 != 4 for i in keys):
        raise ValueError('revisit score requires withheld frames')
    K = np.load(capture/'sensors/K.npy')
    old = {(int(r['i']),int(r['j'])):r for r in read(original)}
    with ThreadPoolExecutor(4) as pool:
        feats = dict(zip(keys, pool.map(lambda k: features(capture/'reference', k, K), keys)))
        pairs = [x for x in pool.map(lambda job: choose(feats, job), jobs)
                 if x is not None and (x[1],x[2]) in old]
    if len(old)!=411 or set(old)!={(i,j) for _,i,j,_,_ in pairs} or len(pairs)!=len(old):
        raise ValueError('pair set changed')
    times = np.rint(np.load(build/'time.npy')*1e9).astype(np.int64)
    ref = np.load(build/'tracks.npz')
    for r in records:
        with np.load(frozen/(r['bank']+'_'+r['fit']+'.npz')) as d:
            ids, poses = d['ids'], d['poses']
        if not np.array_equal(ids, ref['keys']) or len(ids)!=8923:
            raise ValueError('trajectory denominator changed')
        cams = query_cameras(dict(zip(ids,poses)), times)
        if len(cams)!=1270:
            raise ValueError('changed query coverage')
        errors, reliable = [], []
        for tag,i,j,x,y in pairs:
            err = np.median(np.linalg.norm(transform(x,cams[i])-transform(y,cams[j]), axis=1))
            if len(x)!=int(old[i,j]['points']):
                raise ValueError('feature mismatch')
            if r['bank']=='recent' and abs(err-float(old[i,j]['sg']))>1.e-5:
                raise ValueError(('baseline mismatch',i,j,err,old[i,j]['sg']))
            errors.append(err)
            if len(x)>=40:
                reliable.append(err)
        r.update(ate_B_m=ate(poses[:,:3,3], ref['raw']), ate_C_m=ate(poses[:,:3,3], ref['loop']),
                 pairs=len(errors), median_m=np.median(errors), p90_m=np.percentile(errors,90),
                 strong=len(reliable), strong_m=np.median(reliable))
        print(r['bank'],r['fit'],r['ate_C_m'],r['median_m'],r['strong_m'],flush=True)
    with out.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('frozen','capture','build','original','out'):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
