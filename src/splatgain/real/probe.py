"""Single-splat leave-one-out effects within a frozen committed event."""
import argparse
from pathlib import Path

import numpy as np
from ..decision import CORRECT, transitions
from .mapping import optimize, save_json
from .replay import Replay


def profile(replay, i, tol=.10):
    if not 0 <= i < len(replay.records):
        raise ValueError("Bad event index")
    states, _, _ = replay.branch(i)
    _, a = replay.read(i)
    n = len(a["extra"])
    render = replay.renderer
    views = replay.queries
    def depths(state):
        return [render(state.points, q.K, q.pose, q.size)[0][:, :, 4] for q in views]
    true_branch = depths(states["after"])

    def compare(other):
        table = np.zeros((4, 4), dtype=np.int64)
        for base, new, q in zip(depths(other), true_branch, views):
            if (np.isfinite(q.depth) & (q.depth > 0)).any():
                table += transitions(base, new, q.depth, tol)
        if not table.sum():
            raise ValueError("No supported query rays")
        g = int(table[:, CORRECT].sum() - table[CORRECT, CORRECT])
        h = int(table[CORRECT, :].sum() - table[CORRECT, CORRECT])
        return dict(gain=g, harm=h, net=g-h, transitions=table.tolist())

    rows = []
    for k in range(n):
        points = np.delete(a["extra"], k, axis=0)
        branch = optimize(states["base"].add(points), replay.frames[i], replay.cfg, replay.mapper)
        rows.append(dict(local_id=k, pixel=int(a["peak_pixels"][k]),
                         rgb_mse=float(a["peak_scores"][k]), **compare(branch)))
    return dict(name=replay.seq.name, event=i, after=states["after"].fingerprint,
                tol=tol, joint=compare(states["skip"]), points=rows,
                sum_marginals={k: sum(r[k] for r in rows) for k in ("gain", "harm", "net")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sequence")
    p.add_argument("archive")
    p.add_argument("--event", type=int, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--cm", choices=[5, 10], type=int, default=10)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh output path")
    result = profile(Replay(args.sequence, args.archive, args.device), args.event, args.cm / 100)
    print("Selected points", len(result["points"]), "joint", result["joint"]["net"],
          "sum of leave-one-out differences", result["sum_marginals"]["net"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)


if __name__ == "__main__":
    main()
