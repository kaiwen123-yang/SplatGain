"""Post-hoc equal-count controls on frozen rolling maps, never fed to SLAM."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from experiments.v3_map_seed import Tiled, SeedMap, arrays, pairs, queries, setup, score_series
from splatgain.real.sequence import digest


def select(counts, n, rule):
    """Fixed step in stable ID order or descending count, uniform tie order."""
    size = len(counts)
    if n > size or n <= 0:
        raise ValueError("invalid target size")
    ids = np.arange(size)
    if rule == "support":
        # Quantile tie order avoids always preferring the oldest singletons.
        cut = np.partition(counts, size-n)[size-n]
        kept = ids[counts > cut]
        tie = ids[counts == cut]
        need = n-len(kept)
        extra = tie[((np.arange(need)+.5)*len(tie)/need).astype(int)]
        return np.sort(np.r_[kept, extra])
    if rule != "uniform":
        raise ValueError("unknown thinning rule")
    return ((np.arange(n)+.5)*size/n).astype(int)


def controls(base, edited):
    n = len(base.counts)
    out = {"L0": arrays(base), "L5": arrays(edited)}
    for rule in ("uniform", "support"):
        subset = select(edited.counts, n, rule)
        print(rule, n, digest(subset), flush=True)
        if len(subset) != n or not np.all(np.diff(subset) > 0):
            raise RuntimeError("repeated or missing rows")
        kept = {k: v[subset] for k, v in out["L5"].items()}
        out[rule] = kept
        if rule == "uniform":
            scales = kept["log_scale"].copy()
            scales[:, :2] += .5*np.log(len(edited.counts)/n)
            out["area"] = dict(kept, log_scale=scales)
    return out


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--folder", required=True, type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    setup()
    snapshots = [SeedMap.load(a.folder/arm/"final.npz") for arm in ("L0", "L5")]
    if snapshots[0].last_time != snapshots[1].last_time:
        raise ValueError("different horizons")
    maps = controls(*snapshots)
    packets, _ = pairs(a.root)
    score_series(Tiled(a.device), ((i, q, maps) for i, q in queries(a.root, packets)),
                 a.folder, "count")
