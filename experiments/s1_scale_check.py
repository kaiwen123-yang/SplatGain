"""Raw map RGB-D pair reprojection with a common support for all translation scales."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from splatgain.real.sequence import Sequence, digest

CLIPS = {"desk":"real/vista", "hall":"b2/extra/vista_new", "kitchen":"b3/extra/vista_b3",
         "bonn":"real/bonn"}
GRID = np.array([0., .125, .20, .224, .232, .24, .244, .248, .25, .252, .254, .256,
                 .258, .26, .262, .264, .268, .272, .28, .288, .3125, .375, .5, .75, .9, 1., 1.1])


def pairs(count):
    if count % 6:
        raise ValueError("expected six-frame blocks")
    return [(i+a, i+b) for i in range(0, count, 6) for a,b in ((0,3), (1,2), (4,5))]


def valid(z):
    return np.isfinite(z) & (z >= .12) & (z <= 8.)


def direction(a, b, scales=GRID, stride=4):
    """Forward warp from a to b. Only RGB and depth at map-frame pixels are read."""
    h, w = a.depth.shape
    y, x = np.mgrid[1:h:stride, 1:w:stride].reshape(2, -1)
    keep = valid(a.depth[y, x])
    y, x = y[keep], x[keep]
    source = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(a.K).T
    source *= a.depth[y, x, None]
    rotation = b.pose[:3, :3].T @ a.pose[:3, :3]
    translation = b.pose[:3, :3].T @ (a.pose[:3, 3]-b.pose[:3, 3])
    p = source @ (b.K @ rotation).T
    q = b.K @ translation
    center = (x >= .25*w) & (x < .75*w) & (y >= .25*h) & (y < .75*h)
    h, w = b.depth.shape
    indices = []
    common = np.ones(len(x), dtype=bool)
    for scale in scales:
        uvz = p + scale*q
        z = uvz[:, 2]
        uv = uvz[:, :2]/np.where(z[:, None] > .05, z[:, None], 1.)
        u, v = uv.T
        inside = (z > .05) & (u >= 0.) & (v >= 0.) & (u < w-1) & (v < h-1)
        # Dummy zero indices only avoid out-of-bounds gathers, never enter scoring.
        i, j = np.floor(np.where(inside[:, None], uv, 0.)).astype(np.int32).T
        ok = inside & valid(b.depth[j, i]) & valid(b.depth[j+1, i])
        ok &= valid(b.depth[j, i+1]) & valid(b.depth[j+1, i+1])
        common &= ok
        indices.append((i, j, u-i, v-j, z, int(ok.sum())))
    x, y = x[common], y[common]
    rgb = a.rgb[y, x]
    target = np.concatenate((b.rgb, b.depth[..., None]), -1).reshape(-1, 4)
    errors = []
    for i, j, du, dv, z, _ in indices:
        idx = j[common]*w+i[common]
        du, dv = du[common, None], dv[common, None]
        upper = (1.-du)*target[idx]+du*target[idx+1]
        lower = (1.-du)*target[idx+w]+du*target[idx+w+1]
        sample = (1.-dv)*upper+dv*lower
        dz = np.abs(sample[:, 3]-z[common])
        drgb = np.abs(sample[:, :3]-rgb).mean(1)*255.
        errors.append(np.stack((drgb, dz*1000., np.minimum(dz, .1)*1000., dz <= .05), -1))
    return dict(valid_source=int(keep.sum()), individual=[i[-1] for i in indices],
                common=len(x), support_hash=digest(y, x), center=center[common], errors=np.stack(errors))


def reduce_errors(sums, count):
    if count == 0:
        return dict(n=0)
    values = sums/count
    result = dict(n=count)
    for col, name in enumerate(("rgb_mae_255", "depth_mae_mm", "depth_clipped_mae_mm", "depth_inlier_5cm")):
        data = values[:, col]
        best = np.argmax(data) if col == 3 else np.argmin(data)
        result[name] = dict(best=float(GRID[best]), values=data.tolist())
    return result


def run_clip(path):
    seq = Sequence(path, stride=1)
    frames = seq.mapping()
    records, sums, counts = [], {}, {}
    for i, j in pairs(len(frames)):
        a, b = frames[i], frames[j]
        batch = [direction(a, b), direction(b, a)]
        errors = np.concatenate([r.pop("errors") for r in batch], 1)
        center = np.concatenate([r.pop("center") for r in batch])
        full = np.ones(len(center), bool)
        groups = {"full":full, "short" if j-i==1 else "long":full, "center":center, "outer":~center}
        for name, mask in groups.items():
            sums[name] = sums.get(name, 0.) + errors[:, mask].sum(1)
            counts[name] = counts.get(name, 0) + int(mask.sum())
        records.append(dict(ids=[a.uid,b.uid], gap=j-i, seconds=b.time-a.time,
                            directions=batch, scores=reduce_errors(errors.sum(1), len(center))))
    pooled = {k:reduce_errors(v,counts[k]) for k,v in sums.items()}
    winners = {}
    for metric in ("rgb_mae_255", "depth_mae_mm", "depth_clipped_mae_mm", "depth_inlier_5cm"):
        idx = [GRID.tolist().index(x) for x in (.256, 1.)]
        sign = -1 if metric == "depth_inlier_5cm" else 1
        diffs = [sign*(r["scores"][metric]["values"][idx[0]]-r["scores"][metric]["values"][idx[1]])
                 for r in records if r["scores"]["n"]]
        winners[metric] = dict(better_0256=sum(d<0 for d in diffs), better_1=sum(d>0 for d in diffs),
                               tied=sum(d==0 for d in diffs), empty=len(records)-len(diffs))
    return dict(manifest_sha=seq.sha, inputs={f.uid:f.fingerprint for f in frames},
                pairs=records, pooled=pooled, pair_wins=winners)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT/"work")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh path")
    result = dict(scope="Map RGB-D only. No queries. Relative rotations fixed. Translation scaled.",
                  numpy=np.__version__, grid=GRID.tolist(), source="1+4*i both axes",
                  support="Both directions. Every scale in view, positive Z, 4 valid depth neighbors.",
                  clips={})
    for name, folder in CLIPS.items():
        clip = run_clip(args.root/folder/"sequence.json")
        result["clips"][name] = clip
        print(name, clip["pair_wins"], flush=True)
        for k,v in clip["pooled"]["full"].items():
            if k!="n":
                print(k, v["best"], {s:v["values"][GRID.tolist().index(s)] for s in (.256, 1.)}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
