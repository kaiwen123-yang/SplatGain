"""Paired offline evaluation of sealed 640x480 maps on local held RGB-D views.

Input contract: reference/<id>{,.depth} contains LZ4 RGB8 and uint16 mm.
states/{plane,gs}_{sg,go}/<id>.geo packs Z and alpha as 2x480x640 float32.
Matching .rgb files are RGB8. lpips.json is the ordered Squeeze score list.
states/{sg,go}/<id> stores five float32 outputs described by readouts().
All lookups use original frame indices. This tool never estimates a pose.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import json
import math
import numpy as np
from experiments.v3e_paired import ARMS, support, readouts, supported, compare, aggregate, color, save
from splatgain.v3.metrics import ssim

FRAMES = tuple(range(4, 10204, 8))
SECTIONS = (('all', 0, 10204), ('start', 0, 304), ('lap1', 304, 3488),
            ('lap2', 3488, 6464), ('lap3', 6464, 9568), ('end', 9568, 10204))
H, W = 480, 640
LIMIT = 50000


def read(file, shape, dtype):
    from lz4.frame import decompress
    return np.frombuffer(decompress(file.read_bytes()), dtype).reshape(shape)


def histogram(values):
    # Truncate to 0.1 mm bins. Overflow is never used as a numeric quantile.
    bins = np.minimum(values*10000, LIMIT).astype(np.int32)
    return np.bincount(bins, minlength=LIMIT+1)


def quantile(hist, percentile):
    cumulative = hist.cumsum()
    if not cumulative[-1]:
        return None
    q = (int(cumulative[-1])-1)*percentile/100
    lo, hi = math.floor(q), math.ceil(q)
    bounds = np.searchsorted(cumulative, [lo, hi], side='right')
    if bounds[1] >= LIMIT:
        return None
    return float((bounds[0]+(bounds[1]-bounds[0])*(q-lo))/100)


def view(root, method, k):
    ref = root/'reference'
    counts = support(read(ref/f'{k}.depth', (H, W), '<u2'))
    images = {}
    if method == 'controlled':
        pred = [readouts(read(root/'states'/a/str(k), (5, H, W), '<f4')) for a in ARMS]
    else:
        target = read(ref/str(k), (H, W, 3), 'u1')
        pred = []
        for a in ARMS:
            folder = root/'states'/f'{method}_{a}'
            d, alpha = read(folder/f'{k}.geo', (2, H, W), '<f4')
            pred.append({method: supported(d, alpha)})
            image = read(folder/f'{k}.rgb', target.shape, 'u1')
            sse = int(np.square(target.astype('i4')-image).sum(dtype=np.int64))
            images[a] = dict(sse=sse, channels=target.size,
                             ssim=ssim(target.astype('f')/255., image.astype('f')/255.))
    scores, hists = {}, {}
    for name in pred[0]:
        entries, errors = compare(counts, pred[0][name], pred[1][name])
        for a in ARMS:
            scores[name, a] = dict(index=k, **entries[a])
            hists[name, a] = histogram(errors[a])
    return scores, hists, images


def measure(root, method, out, workers):
    import cv2
    cv2.setNumThreads(1)
    tables, hist, colors = {}, {}, {}
    if method != 'controlled':
        distances = {a: json.loads((root/'states'/f'{method}_{a}'/'lpips.json').read_text())
                     for a in ARMS}
        if any(len(v) != len(FRAMES) or not np.isfinite(v).all() for v in distances.values()):
            raise ValueError('unpaired LPIPS scores')
    with ThreadPoolExecutor(workers) as pool:
        work = partial(view, root, method)
        # Keep full-frame arrays and histograms in a bounded set of futures.
        for base in range(0, len(FRAMES), 2*workers):
            group = FRAMES[base:base+2*workers]
            for j, (scores, hists, images) in enumerate(pool.map(work, group)):
                for key, row in scores.items():
                    tables.setdefault(key, []).append(row)
                    if key not in hist:
                        hist[key] = hists[key]
                    else:
                        hist[key] += hists[key]
                for a, image in images.items():
                    colors.setdefault(a, []).append(dict(index=group[j], **image, lpips=distances[a][base+j]))
            if base % (40*workers) == 0:
                print(method, base+len(group), flush=True)
    summary, rgb = [], []
    out.mkdir(exist_ok=False, parents=True)
    for key, data in tables.items():
        name, a = key
        if tuple(r['index'] for r in data) != FRAMES:
            raise ValueError('changed query membership')
        save(out/f'{name}_{a}.csv', data)
        for section, lo, hi in SECTIONS:
            part = [v for v in data if lo <= v['index'] < hi]
            row = dict(rule=name, arm=a, section=section, **aggregate(part))
            if section == 'all':
                if row['valid'] != 192565612 or row['hits'] != int(hist[key].sum()):
                    raise ValueError('changed reference support')
                for level in (50, 95):
                    row[f'p{level}_cm'] = quantile(hist[key], level)
            summary.append(row)
    for a, data in colors.items():
        save(out/f'rgb_{a}.csv', data)
        for section, lo, hi in SECTIONS:
            part = [v for v in data if lo <= v['index'] < hi]
            rgb.append(dict(renderer=method, arm=a, section=section, **color(part)))
    save(out/'geometry.csv', summary)
    if rgb:
        save(out/'appearance.csv', rgb)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('method', choices=('plane', 'gs', 'controlled'))
    p.add_argument('--root', type=Path, default=Path('.'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error('need at least one worker')
    measure(args.root, args.method, args.out, args.workers)
