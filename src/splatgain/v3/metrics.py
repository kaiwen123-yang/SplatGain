"""TUM development scores. Keep raw counts so aggregation never changes support."""
import math
import numpy as np
import cv2
from .trajectory import evaluate


def ssim(x, y):
    """11x11 Gaussian-window RGB SSIM, sigma 1.5, valid centres, dynamic range 1."""
    if min(x.shape[:2]) < 11 or x.shape != y.shape:
        raise ValueError('unpaired or undersized image')
    def blur(a):
        return cv2.GaussianBlur(a, (11, 11), 1.5)[5:-5, 5:-5]
    a, b = blur(x), blur(y)
    vx, vy = blur(x*x)-a*a, blur(y*y)-b*b
    cov = blur(x*y)-a*b
    return float(np.mean((2*a*b+.0001)*(2*cov+.0009) /
                         ((a*a+b*b+.0001)*(vx+vy+.0009)), dtype=np.float64))


def perception(device):
    import lpips
    import torch
    net = lpips.LPIPS(net='squeeze', version='0.1', verbose=False).to(device).eval()

    @torch.inference_mode()
    def distance(x, y):
        def to_tensor(v):
            return torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32,
                                   device=device).permute(2, 0, 1)[None]*2-1
        return float(net(to_tensor(x), to_tensor(y)).item())
    return distance


def image_scores(z, rgb, q, lp=None):
    from splatgain.real.metrics import _edges
    if rgb.shape != q.rgb.shape or z.shape != q.depth.shape or not np.isfinite(rgb).all():
        raise ValueError('invalid or mismatched rendering')
    x, y = np.clip(rgb.astype(np.float32), 0, 1), q.rgb.astype(np.float32)
    truth = q.depth.astype(float)
    valid = np.isfinite(truth) & (truth > 0)
    hit = valid & np.isfinite(z) & (z > 0)
    delta = z-truth
    err = np.abs(delta)
    edge = _edges(q.depth, valid, .10)
    out = dict(sse=float(np.square(x.astype(float)-y).sum()), channels=x.size,
               ssim=ssim(x, y), lpips_squeeze=lp(x, y) if lp else '',
               valid=int(valid.sum()), hit=int(hit.sum()), edge=int(edge.sum()),
               l1_sum_m=float(err[hit].sum()), near=int((hit & (delta < -.10)).sum()),
               far=int((hit & (delta > .10)).sum()), miss=int((valid & ~hit).sum()))
    for cm in [2, 5, 10]:
        good = hit & (err <= cm/100)
        out[f'ok{cm}'] = int(good.sum())
        out[f'edge{cm}'] = int((good & edge).sum())
    if out['near'] + out['far'] + out['miss'] + out['ok10'] != out['valid']:
        raise ArithmeticError('depth partition')
    return out


def pool(rows):
    usable = [r for r in rows if r['status'] == 'ok']
    if not usable:
        return dict(queries=len(rows), scored=0)
    def total(k):
        return sum(float(r[k]) for r in usable)
    def mean(k):
        return total(k)/len(usable)
    def ratio(n, d):
        return n/d if d else ''
    v, h, edge = (total(k) for k in ('valid', 'hit', 'edge'))
    out = dict(queries=len(rows), scored=len(usable), rays=int(v), hits=int(h),
               mean_points=mean('points'), psnr_db=10*math.log10(total('channels')/total('sse'))
               if total('sse') else float('inf'), ssim=mean('ssim'),
               lpips_squeeze=mean('lpips_squeeze') if all(r['lpips_squeeze'] != '' for r in usable) else '',
               hit_l1_cm=ratio(100*total('l1_sum_m'), h),
               l1_miss1m_cm=ratio(100*(total('l1_sum_m')+total('miss')), v))
    for key in ('ok2', 'ok5', 'ok10', 'near', 'far', 'miss', 'edge2', 'edge5', 'edge10'):
        out[key+'_pct'] = ratio(100*total(key), edge if key.startswith('edge') else v)
    return out


def motion_scores(track, reference):
    """Count contiguous loss episodes and returns. Never bridge a missing record silently."""
    import json
    from scipy.spatial.transform import Rotation
    lost = recovered = episodes = fails = 0
    pred, truth = [], []
    for r in track:
        t = float(r['rgb_time'])
        bad = not r['T_wc']
        fails += int(bad)
        episodes += int(bad and not lost)
        recovered += int(lost and not bad)
        lost = bad
        if not bad and t in reference:
            pred.append(np.asarray(json.loads(r['T_wc'])))
            truth.append(reference[t])
    out = dict(attempts=len(track), failed=fails, loss_episodes=episodes, recovered=recovered,
               failure_pct=100*fails/len(track) if track else '',
               recovery_pct=100*recovered/episodes if episodes else '',
               wide=sum(r['status'] == 'wide' for r in track), matched=len(pred))
    if len(pred) < 2:
        return out
    out.update(evaluate(pred, truth))
    e = np.linalg.inv(truth[0]) @ np.asarray(truth)
    a = np.linalg.inv(pred[0]) @ np.asarray(pred)
    err = np.linalg.inv(e) @ a
    out.update(first_rmse_cm=100*np.sqrt(np.square(err[:, :3, 3]).sum(1).mean()),
               first_rmse_deg=np.degrees(np.sqrt(np.mean(Rotation.from_matrix(
                   err[:, :3, :3]).magnitude()**2))))
    return out


def timing(ms):
    times = np.array(ms, float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError('positive durations required')
    return dict(fps=1000/times.mean(), **{f'p{i}_ms': np.percentile(times, i) for i in [50, 95, 99]})
