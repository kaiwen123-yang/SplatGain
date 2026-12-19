"""Offline RGB-D map comparison. Consume sealed paired views only.

Depth arrays are in camera Z metres. A missing prediction never shrinks the
threshold denominator. Scene medians use pooled absolute errors, not medians
of frame medians. No poses or sensor paths are written to aggregate results.
"""
import csv
import math
from pathlib import Path
import numpy as np

ARMS = ('sg', 'go')
BANDS = ('near', 'middle', 'far')
THRESHOLDS = (2, 5, 10, 20, 50, 100)


def check_events(expected, returned, counted, mapped, held):
    """All four clocks refer to the original RGB timestamps, in order."""
    times = list(expected)
    if not times or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('expected strictly increasing timestamps')
    if set(times).intersection(held):
        raise ValueError('query leakage')
    if list(returned) != [(t, t) for t in times]:
        raise ValueError('unequal RGB or depth input')
    if list(counted) != list(zip(times, range(1, len(times)+1))):
        raise ValueError('wrong integration order or count')
    if list(mapped) != times:
        raise ValueError('wrong SplatGain write order')
    return len(times)


def readouts(stack):
    """Compare different depth rules using one sorted, bounded projection.

    Planes use the third local rotation column as normal. Plane estimates
    can vanish for grazing rays, including on a ray with enough opacity.
    """
    first, mass, plane, alpha, first_plane = stack
    if (stack.ndim != 3 or not np.isfinite(stack).all() or stack.min() < 0
            or alpha.max() > 1.000001):
        raise ValueError('invalid depth or opacity')
    hit = first > 0
    # The crossing is recorded before packing alpha to float32.
    if ((hit & (alpha < .5-1e-7)) | (~hit & (alpha > .5+1e-7))).any():
        raise ValueError('opacity and crossing disagree')
    return {
        'first_center': first,
        'first_plane': np.where(hit, first_plane, 0),
        'mean_center': np.divide(mass, alpha, out=np.zeros_like(mass), where=hit),
        'sum_center': np.where(hit, mass, 0),
        'sum_plane': np.where(hit, plane, 0),
    }


def supported(depth, alpha):
    if depth.shape != alpha.shape or not np.isfinite(alpha).all():
        raise ValueError('invalid opacity grid')
    return np.where(alpha >= .5, depth, 0.)


def support(reference_mm):
    if reference_mm.ndim != 2 or reference_mm.dtype != np.uint16:
        raise ValueError('expected a uint16 millimetre image')
    valid = (reference_mm >= 300) & (reference_mm <= 8000)
    z = reference_mm.astype(np.float64) * .001
    edge = np.zeros_like(valid)
    for a, b in [(np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])]:
        jump = valid[a] & valid[b] & (np.abs(reference_mm[a].astype('i4')-reference_mm[b]) > 100)
        edge[a] |= jump
        edge[b] |= jump
    return valid, z[valid], edge[valid]


def compare(context, sg, go):
    """Keep the same reference pixels for both methods and all depth rules."""
    valid, truth, edge = context
    if not truth.size:
        raise ValueError('no valid reference')
    if sg.shape != valid.shape or go.shape != valid.shape:
        raise ValueError('unpaired resolution')
    pred = (sg[valid], go[valid])
    ok = [np.isfinite(v) & (v > 0) for v in pred]
    common = ok[0] & ok[1]
    crosses = []
    data, errors = {}, {}
    bands = (truth <= 2., (truth > 2.) & (truth <= 4.), truth > 4.)
    for arm, d, hit in zip(ARMS, pred, ok):
        n = int(hit.sum())
        diff = d - truth
        err = np.abs(diff)
        v = dict(valid=len(truth), hit=n, common=int(common.sum()), edge=int(edge.sum()),
                 abs_m=float(err[hit].sum()), common_abs_m=float(err[common].sum()),
                 close=int((hit & (diff < -.1)).sum()), distant=int((hit & (diff > .1)).sum()),
                 miss=len(truth)-n, severe=int((hit & (err > 1.)).sum()),
                 capped_m=float(np.where(hit, np.minimum(err, 1.), 1.).sum()))
        for cm in THRESHOLDS:
            v[f'ok{cm}'] = int((hit & (err <= cm/100)).sum())
        for cm in (2, 5, 10):
            v[f'edge{cm}'] = int((edge & hit & (err <= cm/100)).sum())
        within = hit & (err <= .10)
        if v['ok10'] + v['close'] + v['distant'] + v['miss'] != len(truth):
            raise ValueError('invalid partition')
        for key, band in zip(BANDS, bands):
            v[key] = int(band.sum())
            v[key+'_ok10'] = int((within & band).sum())
            v[key+'_hit'] = int((hit & band).sum())
            v[key+'_abs_m'] = float(err[hit & band].sum())
        crosses.append(within)
        data[arm] = v
        errors[arm] = err[hit]
    for arm, own, other in [('sg', 0, 1), ('go', 1, 0)]:
        data[arm]['exclusive10'] = int((crosses[own] & ~crosses[other]).sum())
    return data, errors


def aggregate(rows):
    """All ratios are ratios of counts over the specified set of frames."""
    if not rows:
        raise ValueError('no views')
    def total(key):
        return sum(r[key] for r in rows)

    def rate(key, base='valid'):
        return 100*total(key)/total(base) if total(base) else None

    out = dict(views=len(rows), valid=total('valid'), hits=total('hit'), common=total('common'),
               mae_cm=rate('abs_m', 'hit'), common_cm=rate('common_abs_m', 'common'),
               capped_cm=rate('capped_m'), severe_hit_pct=rate('severe', 'hit'))
    for field in ['close', 'distant', 'miss', 'exclusive10', *[f'ok{i}' for i in THRESHOLDS]]:
        out[field+'_pct'] = rate(field)
    for cm in (2, 5, 10):
        out[f'edge{cm}_pct'] = rate(f'edge{cm}', 'edge')
    for k in BANDS:
        out[k+'_valid'] = total(k)
        out[k+'_ok10_pct'] = rate(k+'_ok10', k)
        out[k+'_mae_cm'] = rate(k+'_abs_m', k+'_hit')
    return out


def color(rows):
    if not rows:
        raise ValueError('no images')
    sse = sum(r['sse'] for r in rows)
    channels = sum(r['channels'] for r in rows)
    return dict(views=len(rows), psnr=10*math.log10(255**2*channels/sse) if sse else math.inf,
                ssim=float(np.mean([r['ssim'] for r in rows])),
                lpips=float(np.mean([r['lpips'] for r in rows])))


def save(path, rows):
    with Path(path).open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
