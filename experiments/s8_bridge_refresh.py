"""Reassociate the frozen natural and pose-only S8-C decisions, without retraining."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments import s8_bridge_data as data
from experiments.s8_bridge_replay import checked_plans, joint
from experiments.s8_reassociate import freeze, apply_plan

MODES = ("standard", "keep", "analytic", "mlp", "plain", "signed", "signed_all")


def audit_action(row, choice):
    if int(row["action"]) != choice.action:
        raise ValueError("the accepted birth groups drifted")
    np.testing.assert_allclose([float(row[f"x{k}"]) for k in range(8)],
                               choice.x*joint.UNITS, rtol=1.e-8, atol=1.e-14)


def replay(room, work, source, bank, backend):
    with (source/f"bridge_{room}.csv").open(encoding="utf-8") as f:
        original = {(r["frozen"], r["mode"], int(r["seed"])):r for r in csv.DictReader(f)}
    actions = dict(zip(bank["frozen"], bank["actions"], strict=True))
    seq = None
    for items, t, code, w, frozen, _, _, _ in data.windows(work, room):
        if code not in (0, 1):
            continue
        # Restore full precision from sealed decisions, not the rounded CSV.
        plans = checked_plans(w, bank["names"], actions[frozen])
        plan = freeze(w.before, w.view)
        if seq is None:
            seq, pose = joint.readout(work, room, items)
        q = seq._read(seq.queries[t//3], True)
        if sum(frame.time < q.time for frame in items) != t+1:
            raise ValueError("different temporal support")
        cache = {}
        for mode, seed, _, choice in plans:
            if mode not in MODES:
                continue
            row = original[frozen, mode, seed]
            audit_action(row, choice)
            key = choice.action, choice.x.tobytes()
            if key not in cache:
                fixed = apply_plan(w.before, w.view, plan, choice, refresh=False)[0]
                updated, _, counts = apply_plan(w.before, w.view, plan, choice, refresh=True)
                metrics, _ = joint.score(updated, pose(q.pose), q, backend)
                cache[key] = (fixed.fingerprint, updated.fingerprint, counts, metrics)
            initial, stamp, (old, new, common), metrics = cache[key]
            if initial != row["state"] or q.uid != row["query"]:
                raise ValueError("reloading the original update changed the map or query")
            if mode in ("standard", "keep") and stamp != initial:
                raise ValueError("reassociation changed the zero correction")
            yield dict(room=room, step=t, case=code, query=q.uid, frozen=frozen, mode=mode,
                       seed=seed, action=choice.action, previous=initial, state=stamp,
                       prior_count=old, new_count=new, common=common,
                       paired_delta=metrics["all_ok10"]-int(row["all_ok10"]), **metrics)
        print(room, t, code, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT/"work")
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rooms", nargs="+", choices=data.ROOMS, default=data.ROOMS)
    args = parser.parse_args()
    joint.setup()
    raster = joint.Tiled(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.decisions, allow_pickle=False) as bank, args.output.open("x", encoding="utf-8", newline="") as f:
        writer = None
        for room in args.rooms:
            for row in replay(room, args.work, args.source, bank, raster):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
            f.flush()


if __name__ == "__main__":
    main()
