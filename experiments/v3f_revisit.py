"""Post-seal checks on withheld RGB-D, with no external trajectory required.

Candidate windows are fixed by frame numbers. Never use a tested pose to
retrieve, fit or filter an image pair. False matches in corridors are possible.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import cv2
import numpy as np
from experiments.v3e_measure import FRAMES, read
from experiments.v3e_paired import ARMS, save
from experiments.v3f_paths import parse
from splatgain.odometry import xyz, project, transform

LAPS = ((304, 3488), (3488, 6464), (6464, 9568))


def pair_windows():
    for a, b in [(1,0), (2,0), (2,1)]:
        lo, hi = LAPS[a]
        left, right = LAPS[b]
        for k in range(lo+4, hi, 16):
            where = left+(k-lo)*(right-left)/(hi-lo)
            yield f'{a+1}-{b+1}', k, [j for j in range(left+4, right, 16)
                                        if abs(j-where) <= 170]


def consensus(x, y, seed, radius=.10):
    """Find a relative rigid transform from correspondences alone."""
    if len(x) < 12:
        return np.zeros(len(x), bool)
    rng = np.random.default_rng(seed)
    keys = rng.integers(len(x), size=(160,3))
    keys = keys[(np.diff(np.sort(keys),axis=1)>0).all(axis=1)]
    a, b = x[keys], y[keys]
    mx, my = a.mean(1), b.mean(1)
    rot = rotations(a-mx[:,None], b-my[:,None])
    err = (x-mx[:,None])@rot + my[:,None]-y
    m = np.sum(err**2, axis=-1) <= radius**2
    good = m[np.argmax(m.sum(1))]
    for _ in range(2):
        if good.sum() < 3:
            break
        mx, my = x[good].mean(0), y[good].mean(0)
        T = rotations((x[good]-mx)[None], (y[good]-my)[None])[0]
        good = np.linalg.norm((x-mx)@T+my-y, axis=1) <= radius
    return good


def rotations(x, y):
    u, _, v = np.linalg.svd(x.transpose(0,2,1)@y)
    u[np.linalg.det(u@v) < 0,:,-1] *= -1
    return u@v


def acquire(root, k):
    image = read(root/str(k), (480,640,3), 'u1')
    z = read(root/f'{k}.depth', (480,640), '<u2')
    return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY), z


def features(folder, k, K):
    image, depth = acquire(folder, k)
    keypoints, desc = cv2.SIFT_create(nfeatures=750, contrastThreshold=.014,
                                      edgeThreshold=12).detectAndCompute(image,None)
    if desc is None:
        return None
    uv = np.array([p.pt for p in keypoints])
    x,y = np.rint(uv).astype(int).T
    d = cv2.medianBlur(depth,5)[y,x]*.001
    ok = (d>=.32)&(d<=6.5)&(np.abs(depth[y,x]*.001-d)<.10)
    if ok.sum() < 12:
        return None
    bins = (x//80)+8*(y//80)
    f = np.sqrt(desc/np.maximum(desc.sum(1,keepdims=True), 1))
    return f[ok], xyz(uv[ok], d[ok], K), bins[ok]


def mutual(a,b):
    def pairs(x,y):
        return {m.queryIdx:m.trainIdx for m,n in cv2.BFMatcher().knnMatch(x,y,k=2)
                if m.distance < .73*n.distance}
    first, second = pairs(a,b), pairs(b,a)
    return [(i,j) for i,j in first.items() if second.get(j)==i]


def choose(records, job):
    tag, k, candidates = job
    if records[k] is None:
        return None
    f, x, bx = records[k]
    best = None
    for j in candidates:
        if records[j] is None:
            continue
        g, y, by = records[j]
        matches = mutual(f,g)
        if len(matches) < 12:
            continue
        u, v = np.array(matches).T
        m = consensus(x[u], y[v], k*11000+j)
        if m.sum() < max(12, .4*len(matches)):
            continue
        if min(len(np.unique(bx[u[m]])), len(np.unique(by[v[m]]))) < 4:
            continue
        if best is None or m.sum()>len(best[3]):
            best = tag,k,j,x[u[m]],y[v[m]]
    return best


def optical(folder, k, K, earlier, query):
    # Predict sparse optical flow from k-1 to a held frame at k using the
    # interpolation of estimated poses. No images from k enter the systems.
    left = cv2.imread(str(folder/'sensors/rgb'/f'{k-1:05}.png'),0)
    z = cv2.imread(str(folder/'sensors/depth'/f'{k-1:05}.png'),-1)
    current, _ = acquire(folder/'reference',k)
    p = cv2.goodFeaturesToTrack(left,450,.003,9,blockSize=5)
    if p is None:
        return None
    q, status, err = cv2.calcOpticalFlowPyrLK(left,current,p,None,winSize=(21,21),maxLevel=3)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(current,left,q,None,winSize=(21,21),maxLevel=3)
    x,y = np.rint(p[:,0]).astype(int).T
    d = cv2.medianBlur(z,5)[y,x]*.001
    ok = ((status[:,0]>0)&(valid[:,0]>0)&(err[:,0]<20)
          &(np.linalg.norm(back[:,0]-p[:,0],axis=1)<.7)
          &(d>0)&(abs(d-z[y,x]*.001)<.08)
          &(q[:,0,0]>=3)&(q[:,0,0]<637)&(q[:,0,1]>=3)&(q[:,0,1]<477))
    if ok.sum()<6:
        return None
    obj = xyz(p[ok,0], d[ok], K)
    result = dict(index=k, matches=len(obj))
    for arm in ARMS:
        if k-1 not in earlier[arm] or not np.isfinite(query[arm][k]).all():
            return None
        points = transform(obj,np.linalg.solve(query[arm][k],earlier[arm][k-1]))
        residual = np.linalg.norm(project(points,K)-q[ok,0], axis=1)
        residual[points[:,2]<=0] = np.inf
        result[arm] = float(np.median(residual))
    return result


def run(root, out, workers):
    cv2.setNumThreads(1)
    K = np.load(root/'sensors/K.npy')
    query = {a: np.load(out/f'{a}_views.npy') for a in ARMS}
    with (root/'sensors/list.csv').open() as stream:
        stamps = {int(r['id']):int(r['t']) for r in csv.DictReader(stream)}
    earlier = {a: parse(root/(a+'Run'),a,'final',stamps)[0] for a in ARMS}
    jobs = list(pair_windows())
    ks = sorted({j for _,k,subset in jobs for j in [k]+subset})
    if not set(ks) <= set(FRAMES):
        raise ValueError('non-query candidate')
    with ThreadPoolExecutor(workers) as pool:
        rec = dict(zip(ks, pool.map(lambda k: features(root/'reference', k, K), ks)))
        pairs = [v for v in pool.map(lambda j: choose(rec,j),jobs) if v is not None]
        print('candidate pairs',len(jobs),'verified',len(pairs),flush=True)
        local = [r for r in pool.map(lambda k: optical(root,k,K,earlier,query), FRAMES)
                 if r is not None]
    save(out/'flow.csv', local)
    full = []
    for tag,k,j,x,y in pairs:
        if not all(np.isfinite(query[a][[k,j]]).all() for a in ARMS):
            continue
        r = dict(pair=tag,i=k,j=j,points=len(x))
        for a in ARMS:
            err = np.linalg.norm(transform(x,query[a][k])-transform(y,query[a][j]),axis=1)
            r[a] = float(np.median(err))
        full.append(r)
    if full:
        save(out/'revisits.csv', full)
    else:
        with (out/'revisits.csv').open('x') as f:
            f.write('pair,i,j,points,sg,go\n')
    result = []
    for label in ['2-1','3-1','3-2','all']:
        v = [r for r in full if r['pair']==label or label=='all']
        for a in ARMS:
            d = [e[a] for e in v]
            result.append(dict(pair=label, arm=a, pairs=len(v), points=sum(r['points'] for r in v),
                               median_m=np.median(d) if d else '', p90_m=np.percentile(d,90) if d else ''))
    save(out/'repeat_summary.csv', result)
    stats = dict(attempted=len(jobs), qualified=len(pairs), paired=len(full), flow_pairs=len(local))
    for a in ARMS:
        stats[a+'_flow_px'] = float(np.median([v[a] for v in local]))
    (out/'local.json').write_text(json.dumps(stats))
    print(stats,flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    run(a.root, a.out, a.workers)
