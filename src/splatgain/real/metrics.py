"""Paired surface and color diagnostics for two map branches on fixed views."""
from math import fsum, log10
from numbers import Integral

import numpy as np

from ..decision import CORRECT, FAR, MISS, NEAR, transitions

_SCHEMA = "paired-event-v1"
_STATES = ("near", "correct", "far", "miss")
_REGIONS = ("full", "object", "ring", "edge", "non_edge")
_KERNEL = np.exp(-0.5 * (np.arange(-5, 6, dtype=float) / 1.5) ** 2)
_KERNEL /= _KERNEL.sum()


def _ratio(n, d):
    return float(n / d) if d else None


def _blur(x):
    """11x11 Gaussian, separable, reflect without repeating the edge pixel."""
    for axis in (1, 0):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (5, 5)
        padded = np.pad(x, pads, mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 11, axis=axis)
        x = np.einsum("ijk,k->ij", windows, _KERNEL)
    return x


def _colors(preds, truth):
    """Return per-pixel squared error summed over RGB, and mean channel SSIM."""
    sse = [np.square(pred - truth).sum(axis=-1) for pred in preds]
    exact = [not np.any(err) for err in sse]
    maps = [np.full(truth.shape[:2], float(same)) for same in exact]
    if not all(exact):
        for ch in range(3):
            y = truth[:, :, ch]
            my = _blur(y)
            vy = np.maximum(0, _blur(y * y) - my * my)
            for k, pred in enumerate(preds):
                if exact[k]:
                    continue
                x = pred[:, :, ch]
                mx = _blur(x)
                vx = np.maximum(0, _blur(x * x) - mx * mx)
                cov = _blur(x * y) - mx * my
                mean_term = (2 * mx * my + 0.01**2) / (mx**2 + my**2 + 0.01**2)
                structure = (2 * cov + 0.03**2) / (vx + vy + 0.03**2)
                maps[k] += mean_term * structure / 3
    return list(zip(sse, maps))


def _ring(mask, radius):
    """Chebyshev dilation minus the original mask, clipped at the image border."""
    h, w = mask.shape
    radius = min(radius, max(h, w))
    sat = np.pad(mask, ((1, 0), (1, 0))).cumsum(0, dtype=np.int64).cumsum(1)
    y, x = np.ogrid[:h, :w]
    a, b = np.maximum(y - radius, 0), np.minimum(y + radius + 1, h)
    c, d = np.maximum(x - radius, 0), np.minimum(x + radius + 1, w)
    return (sat[b, d] - sat[a, d] - sat[b, c] + sat[a, c] > 0) & ~mask


def _edges(gt, valid, threshold):
    edge = np.zeros_like(valid)
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        pair = valid[a] & valid[b]
        diff = np.subtract(gt[a], gt[b], out=np.zeros_like(gt[a]), where=pair)
        jump = pair & (np.abs(diff) > threshold)
        edge[a] |= jump
        edge[b] |= jump
    return edge


def _branch(marginal, pixels, common, abs_sum_m, common_abs_sum_m, rgb_sse, ssim_sum):
    n, misses = int(marginal.sum()), int(marginal[MISS])
    hits = n - misses
    mse = _ratio(rgb_sse, pixels * 3)
    return dict(hits=hits, misses=misses, correct=int(marginal[CORRECT]),
                hit_rate=_ratio(hits, n), miss_rate=_ratio(misses, n),
                near_rate=_ratio(marginal[NEAR], n), far_rate=_ratio(marginal[FAR], n),
                correct_rate=_ratio(marginal[CORRECT], n),
                abs_sum_m=abs_sum_m, mae_m=_ratio(abs_sum_m, hits),
                common_abs_sum_m=common_abs_sum_m, common_mae_m=_ratio(common_abs_sum_m, common),
                rgb_sse=rgb_sse, rgb_mse=mse, rgb_exact=(rgb_sse == 0 if pixels else None),
                psnr_db=(-10 * log10(mse) if mse else None),
                ssim_sum=ssim_sum, ssim=_ratio(ssim_sum, pixels))


def _summarize(table, pixels, available, supported, old, new):
    rows, cols = table.sum(1), table.sum(0)
    n = int(rows.sum())
    common = int(table[:MISS, :MISS].sum())
    gain = int(cols[CORRECT] - table[CORRECT, CORRECT])
    harm = int(rows[CORRECT] - table[CORRECT, CORRECT])
    status = ("no_mask" if not available else "empty_region" if not pixels
              else "no_valid_depth" if not n else "ok")
    return dict(status=status, pixels=pixels, available_views=available, depth_views=supported,
                valid_depth=n, common_hits=common, transitions=table.tolist(),
                gain_count=gain, harm_count=harm, net_count=gain - harm,
                gain=_ratio(gain, n), harm=_ratio(harm, n), net=_ratio(gain - harm, n),
                harm_given_correct=_ratio(harm, rows[CORRECT]),
                old=_branch(rows, pixels, common, **old),
                new=_branch(cols, pixels, common, **new))


def _report(settings, views, regions):
    return dict(schema=_SCHEMA, state_order=list(_STATES), settings=settings,
                views=views, regions=regions)


def evaluate_view(old_depth, new_depth, gt_depth, old_rgb, new_rgb, gt_rgb,
                  object_mask=None, *, tol=0.10, edge_threshold=0.10, ring_px=3):
    """Evaluate one aligned pair. Depth is axial Z in meters. +inf denotes a miss."""
    if (not np.isfinite([tol, edge_threshold]).all() or min(tol, edge_threshold) < 0
            or not isinstance(ring_px, Integral) or isinstance(ring_px, bool) or ring_px < 0):
        raise ValueError("Invalid tolerance, depth edge threshold or ring radius")
    settings = dict(tol=float(tol), edge_threshold=float(edge_threshold), ring_px=int(ring_px))
    depth = [np.asarray(x, dtype=float) for x in (old_depth, new_depth, gt_depth)]
    old, new, gt = depth
    if gt.ndim != 2 or 0 in gt.shape or old.shape != gt.shape or new.shape != gt.shape:
        raise ValueError("Expected paired non-empty HxW depth maps")
    valid = np.isfinite(gt) & (gt > 0)
    for x in (old, new):
        if np.any(valid & (np.isnan(x) | (x <= 0))):
            raise ValueError("Predicted depth must be positive or +inf on valid rays")
    rgb = [np.asarray(x, dtype=float) for x in (old_rgb, new_rgb, gt_rgb)]
    if any(x.shape != gt.shape + (3,) or not np.isfinite(x).all()
           or x.min() < 0 or x.max() > 1 for x in rgb):
        raise ValueError("Expected finite, aligned HxWx3 RGB images in [0, 1]")
    obj = np.zeros_like(valid) if object_mask is None else np.asarray(object_mask)
    if obj.shape != gt.shape or obj.dtype != np.bool_:
        raise ValueError("Expected a boolean HxW object mask")
    edge = _edges(gt, valid, edge_threshold)
    ring = _ring(obj, int(ring_px)) if object_mask is not None else obj
    masks = dict(full=np.ones_like(valid), object=obj, ring=ring, edge=edge,
                 non_edge=valid & ~edge)
    color = _colors(rgb[:2], rgb[2])
    common = valid & np.isfinite(old) & np.isfinite(new)
    errors = [np.abs(np.subtract(pred, gt, out=np.zeros_like(gt),
                                 where=valid & np.isfinite(pred))) for pred in (old, new)]
    regions = {}
    for key, mask in masks.items():
        available = int(key not in ("object", "ring") or object_mask is not None)
        keep = valid & mask
        supported = int(keep.any())
        if supported:
            table = transitions(old[keep], new[keep], gt[keep], tol)
        else:
            table = np.zeros((4, 4), dtype=np.int64)

        def totals(i):
            err, (sse, ssim) = errors[i], color[i]
            return dict(abs_sum_m=float(err.sum(where=keep)),
                        common_abs_sum_m=float(err.sum(where=common & mask)),
                        rgb_sse=float(sse.sum(where=mask)), ssim_sum=float(ssim.sum(where=mask)))

        regions[key] = _summarize(table, int(mask.sum()), available, supported, totals(0), totals(1))
    return _report(settings, 1, regions)


def aggregate_views(reports):
    """Pool reports, including previously pooled subsets, without averaging ratios."""
    reports = list(reports)
    if not reports:
        raise ValueError("At least one view is required")
    settings = reports[0]["settings"]
    if any(r["schema"] != _SCHEMA or r["settings"] != settings
           or r["state_order"] != list(_STATES) for r in reports):
        raise ValueError("Cannot pool different metrics protocols")
    regions = {}
    for key in _REGIONS:
        rows = [r["regions"][key] for r in reports]
        counts = np.asarray([row["transitions"] for row in rows])
        if (counts.shape != (len(rows), 4, 4) or counts.dtype.kind not in "iu"
                or np.any(counts < 0) or np.any(counts.sum((1, 2)) != [r["valid_depth"] for r in rows])):
            raise ValueError("Invalid transition counts")

        def totals(branch):
            return {name: fsum(row[branch][name] for row in rows)
                    for name in ("abs_sum_m", "common_abs_sum_m", "rgb_sse", "ssim_sum")}

        regions[key] = _summarize(counts.sum(0, dtype=np.int64),
                                  sum(r["pixels"] for r in rows),
                                  sum(r["available_views"] for r in rows),
                                  sum(r["depth_views"] for r in rows),
                                  totals("old"), totals("new"))
    return _report(settings, sum(r["views"] for r in reports), regions)
