"""Additional C0/C3W/C5/C7 map checks using the C6 evaluator and common queries."""
import argparse
from copy import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s8_joint import low, setup
from experiments.s9_report import read, save
from experiments.v3_track_anchor import evaluate
from experiments.v3_tum_map import verify_track
from experiments.v3_tum_report import pool
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames
from splatgain.v3.tum import pairs, role


def check(root, track, out, arm, device):
    out.mkdir(parents=True, exist_ok=False)
    packets, _ = pairs(root)
    pred = verify_track(packets, read(track))
    model = SeedMap(max_additions=3072)
    queries = []
    frames = []
    for i, (t, _, line) in enumerate(packets):
        if role(i, 40) == "query":
            queries.append((i, copy(model)))
            continue
        if i % 8:
            continue
        if i in pred:
            frame = next(read_frames([line], root))
            model.update(low(frame, pred[i]))
        frames.append(dict(index=i, integrated=int(i in pred), points=len(model.counts)))
    save(out/"frames.csv", frames)
    scores, missing = evaluate(root, packets, queries, model, arm, device)
    if missing:
        save(out/"missing.csv", missing)
    save(out/"scores.csv", scores)
    summaries = []
    for clock in ("arrival", "final"):
        block = [r for r in scores if r["clock"] == clock]
        pooled = pool(block)
        edge = sum(r["edge_rays"] for r in block)
        edge2 = sum(r["edge_ok2"] for r in block)
        summaries.append(dict(arm=arm, device=device, clock=clock, attempted=len(frames),
                              integrated=sum(r["integrated"] for r in frames),
                              revisions=0, missing=len(missing), points=len(model.counts),
                              edge_ok2_pct=100*edge2/edge if edge else "", **pooled))
    save(out/"summary.csv", summaries)
    print(arm, summaries[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=["C0", "C1", "C2", "C3", "C4", "C5", "C3W", "C7"],
                        default=["C3W", "C7"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    setup()
    for arm in args.arms:
        sub = {"C0": "40", "C1": "kf", "C2": "guard"}.get(arm)
        track = (args.base/(args.source.name+"_"+sub) if sub else args.source/arm)/"track.csv"
        check(args.root, track, args.source/(arm+"_map"), arm, args.device)
