"""Held-out B1 rays, without training. Compare a ray operator to raster.cu."""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s1_visibility import composite
from splatgain.decision import transitions
from splatgain.real.replay import Replay


def grid(size):
    mask = np.zeros(size, dtype=bool)
    mask[2::4, 2::4] = True
    return mask


def project(points, K, pose):
    """B1 isotropic projection, stable float32 z sort, no depth-reference filter."""
    cam = (points[:, :3].astype(float) - pose[:3, 3]) @ pose[:3, :3]
    ids = np.flatnonzero(cam[:, 2] >= .01)
    ids = ids[np.argsort(cam[ids, 2].astype('f'), kind="stable")]
    x, y, z = cam[ids].T
    u, v = (K[0, 0]*x + K[0, 1]*y)/z, K[1, 1]*y/z
    s = np.square(points[ids, 3].astype('f'))/(z*z)
    xx = s*(K[0, 0]**2 + K[0, 1]**2 + u*u) + .09
    xy = s*(K[0, 1]*K[1, 1] + u*v)
    yy = s*(K[1, 1]**2 + v*v) + .09
    det = xx*yy - xy*xy
    params = (u+K[0, 2], v+K[1, 2], z, yy/det, -xy/det, xx/det)
    return ids, tuple(a.astype('f') for a in params)


def samples(points, projection, x, y):
    ids, (u, v, z, a, b, c) = projection
    dx, dy = np.float32(x)-u, np.float32(y)-v
    power = a*dx*dx + 2*b*dx*dy + c*dy*dy
    hit = power <= 16.
    chosen = ids[hit]
    kernel = np.exp(-.5*power[hit])
    return chosen, z[hit], kernel*points[chosen, 7]


def surface(alpha, z):
    """First absolute 50% hit in supplied order. No depth derivatives."""
    crossed = np.flatnonzero(1.-np.cumprod(1.-alpha) >= .5)
    return float(z[crossed[0]]) if len(crossed) else np.inf


def inspect_grid(points, view, mapper):
    args = points, view.K, view.pose, view.size
    ref, _ = mapper(*args)
    mask = grid(view.size)
    # The residual is exactly zero off-grid. No per-pixel C++ backward needed.
    target = ref[:, :, :3].copy()
    target[mask] = view.rgb[mask]
    same, grad = mapper(*args, target)
    np.testing.assert_array_equal(same, ref)

    projection = project(points, view.K, view.pose)
    signed = np.zeros(len(points))
    positive = np.zeros(len(points))
    touched = np.zeros(len(points), dtype=bool)
    normal, reverse, count = [], [], []
    for y, x in zip(*np.nonzero(mask)):
        ids, z, alpha = samples(points, projection, x, y)
        colors = points[ids, 4:7].astype(float)
        rgb, w, jac = composite(alpha, colors, np.zeros(3))
        rev, _, _ = composite(alpha[::-1], colors[::-1], np.zeros(3))
        normal.append([*rgb, 1.-w[-1], surface(alpha, z)])
        reverse.append([*rev, surface(alpha[::-1], z[::-1])])
        count.append(len(ids))
        err = rgb - view.rgb[y, x]
        # Convert an effective-alpha derivative to stored Gaussian opacity.
        factor = alpha.astype(float)/points[ids, 7]
        signed[ids] += (jac @ err)*factor
        positive[ids] += w[:-1]*(colors @ err)*factor
        touched[ids] = True
    normal, reverse, reference = np.asarray(normal), np.asarray(reverse), ref[mask]
    np.testing.assert_allclose(normal[:, :4], reference[:, :4], rtol=0., atol=2.e-6)
    np.testing.assert_array_equal(normal[:, 4], reference[:, 4])
    truth = grad[:, 3]
    np.testing.assert_allclose(signed, truth, rtol=0., atol=1.e-5)
    support = np.abs(truth) > 1.e-5
    if not touched.any() or not support.any():
        raise ValueError("No usable gradient support")

    def errors(est):
        err = np.abs(est-truth)
        return dict(max_abs=float(err.max()), mae_touched=float(err[touched].mean()),
                    wrong_sign=int((np.sign(est[support]) != np.sign(truth[support])).sum()))

    return ref, dict(
        grid_rays=len(count), overlapping=int((np.array(count) > 1).sum()),
        samples=sum(count), touched_points=int(touched.sum()),
        finite_depth=int(np.isfinite(reference[:, 4]).sum()),
        rgb_max_abs=float(np.max(np.abs(normal[:, :3]-reference[:, :3]))),
        opacity_max_abs=float(np.max(np.abs(normal[:, 3]-reference[:, 3]))),
        depth_mismatches=int((normal[:, 4] != reference[:, 4]).sum()),
        reverse_rgb_mae=float(np.abs(reverse[:, :3]-reference[:, :3]).mean()),
        reverse_depth_mismatches=int((reverse[:, 3] != reference[:, 4]).sum()),
        sign_support=int(support.sum()), signed_suffix=errors(signed),
        value_allocation_proxy=errors(positive))


def run(root):
    results = ROOT/"results"
    frozen = json.loads((results/"b3/quality.json").read_text(encoding="utf8"))
    scenes = {}
    for name in ("bonn", "vista"):
        folder = root/name
        r = Replay(folder/"sequence.json", folder/"tx02", "cpu")
        q, state = r.queries[0], r.final
        base = frozen[name]["b1"]
        with gzip.open(results/f"real_v1/{name}_report.json.gz", "rt", encoding="utf8") as f:
            audit = json.load(f)
        if (q.uid != audit["query_ids"][0] or q.fingerprint != audit["query_hashes"][q.uid]
                or r.seq.sha != audit["sequence_sha256"] or asdict(r.cfg) != audit["config"]
                or state.fingerprint != base["final"] or state.fingerprint != audit["events"][-1]["after"]):
            raise ValueError("Frozen input, camera, configuration or final state changed")
        image, stats = inspect_grid(state.points, q, r.mapper)
        for cm in (10, 5):
            counts = transitions(image[..., 4], image[..., 4], q.depth, tol=cm/100)
            np.testing.assert_array_equal(counts, base["per_view"][str(cm)][0])
            stats[f"full_view_{cm}cm"] = counts.diagonal().tolist()
        scenes[name] = dict(query=q.uid, final=state.fingerprint, **stats)
    return dict(scope="B1 CPU frozen final map, first held-out view; operator check only",
                grid="160x120, zero-based y=2::4 and x=2::4, no truth mask",
                full_view_order="near/correct/far/miss on valid reference depths",
                loss="0.5 sum squared RGB over grid, fixed projection and order",
                sign_threshold=1.e-5, scenes=scenes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("work/real"))
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    if opts.output.exists():
        p.error("Choose a fresh output path")
    result = run(opts.root)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    with opts.output.open("x", encoding="utf8", newline="") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2))
