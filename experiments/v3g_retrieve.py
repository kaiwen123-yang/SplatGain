"""Sensor-only shadow retrieval. Never supply a route, pose or query to search."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path

import numpy as np

POLICIES = ('recent', 'stride4', 'mixed', 'unbounded')


def banks(i, phases=False):
    if i < 0 or i % 8:
        raise ValueError('expected an anchor')
    old = list(range(0, i, 8))
    # Select before removing the active 16, as in the original front end.
    mixed = old[-32:]+[j for j in old[:-32] if j % 64 == 0][-128:]
    if phases:
        return {f'phase{k}': old[k::4][-160:] for k in range(4)}
    return dict(recent=old[-160:], stride4=old[::4][-160:],
                mixed=sorted(mixed), unbounded=old)


def load_features(path, i):
    from splatgain.v3_track_pair import Features
    with np.load(path/f'{i}.npz', allow_pickle=False) as r:
        if int(r['index']) != i:
            raise ValueError('wrong anchor')
        f = None if 'desc' not in r else Features(
            r['K'], (480, 640), r['image'], r['points'], r['desc'].astype('f'), r['orb'])
        return f, r['thumb'].ravel(), str(r['digest'])


def search(i, items, thumbs, phases=False):
    import cv2
    from splatgain.v3_track_loop import similarity
    from splatgain.v3_track_pair import pair
    f = items[i]
    sims = thumbs[:i//8] @ thumbs[i//8]
    scores, verified = {}, {}
    for policy, ids in banks(i, phases).items():
        eligible = [j for j in ids if j < i-128 and items[j] is not None]
        shortlist = sorted(eligible, key=lambda j: (-sims[j//8], j))[:12] if f else []
        for j in shortlist:
            if j not in scores:
                scores[j] = similarity(f.orb, items[j].orb)
        ranked = sorted(shortlist, key=lambda j: (-scores[j], j))[:4]
        for rank, j in enumerate(ranked or [-1], 1):
            if j not in verified:
                link, info = None, dict(status='empty' if j < 0 else 'appearance')
                if j >= 0 and scores[j] >= 8:
                    cv2.setRNGSeed(i*11000+j)
                    link, info = pair(items[j], f)
                verified[j] = link, info
            link, info = verified[j]
            row = dict(i=i, policy=policy, retained=len(ids), eligible=len(eligible),
                       rank=rank, j=j, score=scores.get(j, 0), status=info['status'],
                       inliers=info.get('inliers', 0), xyz_m=info.get('xyz_m', ''))
            for k in range(12):
                row[f't{k}'] = '' if link is None else link.ravel()[k]
            yield row


def run(cache, sensors, output, workers, phases=False):
    import cv2
    cv2.setNumThreads(1)
    with sensors.open() as stream:
        manifest = {int(r['id']): r['sha'] for r in csv.DictReader(stream)}
    idx = list(range(0, 10204, 8))
    items, thumbs = {}, []
    for i in idx:
        f, t, digest = load_features(cache, i)
        if digest != manifest[i]:
            raise ValueError('input mismatch')
        items[i] = f
        thumbs.append(t)
    thumbs = np.stack(thumbs)

    def task(i):
        return list(search(i, items, thumbs, phases))

    with ThreadPoolExecutor(workers) as pool, output.open('x', newline='') as stream:
        writer = None
        for n, batch in enumerate(pool.map(task, idx[::4])):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(batch[0]))
                writer.writeheader()
            writer.writerows(batch)
            if n % 50 == 0:
                print('probe', n, flush=True)
    print('sealed', hashlib.sha256(output.read_bytes()).hexdigest(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'sensors', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--phases', action='store_true')
    run(**vars(p.parse_args()))
