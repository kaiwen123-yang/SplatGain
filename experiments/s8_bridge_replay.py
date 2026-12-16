"""Seal sensor-only checks, apply each real map edit, then read the next query."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments import s8_bridge_data as data
from experiments.s8_bridge_data import joint
from splatgain.window import ACTIONS, LIMIT, UNITS, RIDGE, Choice, robust


def checked_plans(w, names, predictions):
    """Use only the two local fitting views and the original motion prior."""
    legal = data.allowed(w)
    all_groups = int(np.flatnonzero(legal)[-1])

    def make(x, action):
        if (not legal[action] or not np.isfinite(x).all() or (np.abs(x) > LIMIT).any()):
            raise ValueError("invalid sealed prediction")
        r = w.residual(x, ACTIONS[action])
        loss = robust(r) + .5*np.dot(RIDGE*x, x)
        if not np.isfinite(loss):
            raise ValueError("non-finite observation fit")
        return Choice(x, action, float(loss))

    keep = make(np.zeros(8), 0)
    standard = make(np.zeros(8), all_groups)
    plans = [("standard", 0, standard, standard), ("keep", 0, keep, keep)]
    for label, row in zip(names, predictions, strict=True):
        mode, _, seed = label.partition("_")
        start = make(row[1:], int(row[0]))
        final = start if start.loss <= keep.loss else keep
        plans.append((mode, int(seed or 0), start, final))
        if mode == "signed":
            # Cross the accepted continuous correction with standard births.
            # Do not select a different correction or repeat the veto.
            transplanted = make(final.x, all_groups)
            plans.append(("signed_all", int(seed), transplanted, transplanted))
    return plans


def render_rows(w, plans, meta, nominal, target, query, pose, backend):
    cache = {}
    for mode, seed, requested, final in plans:
        key = final.action, final.x.tobytes()
        if key not in cache:
            model, T = w.write(final)
            scores, good = joint.score(model, pose(query.pose), query, backend)
            cache[key] = model.fingerprint, len(model.counts), T, scores, good
        stamp, count, T, scores, good = cache[key]
        if mode == "standard":
            control = good
        diff = good-control
        shift, angle = joint.error(T, nominal)
        distance, rotation = joint.error(T, target)
        yield dict(**meta, query=query.uid, mode=mode, seed=seed, state=stamp, points=count,
                   proposed=requested.action, proposal_cost=requested.loss,
                   reverted=int(final is not requested), action=final.action, cost=final.loss,
                   to_base_mm=shift, to_base_mrad=angle, to_given_mm=distance, to_given_mrad=rotation,
                   **{f"x{i}":v for i, v in enumerate(final.x*UNITS)},
                   repair=int((diff > 0).sum()), harm=int((diff < 0).sum()), **scores)


def evaluate(work, room, out, sealed, backend):
    seq = None
    records = dict(zip(sealed["frozen"], sealed["actions"], strict=True))
    if len(records) != len(sealed["actions"]):
        raise ValueError("duplicate observation stamps")
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = None
        for items, t, code, w, frozen, nominal, _, _ in data.windows(work, room):
            plans = checked_plans(w, sealed["names"], records[frozen])
            if seq is None:
                seq, pose = joint.readout(work, room, items)
            q = seq._read(seq.queries[t//3], True)
            if sum(v.time < q.time for v in items) != t+1:
                raise ValueError("held camera precedes decision")
            target = pose(np.asarray(seq.maps[t]["T_wc"]))
            meta = dict(room=room, step=t, case=code, frozen=frozen)
            for row in render_rows(w, plans, meta, nominal, target, q, pose, backend):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
            if code == 7:
                f.flush()
                print(room, t, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--work", type=Path, default=ROOT/"work")
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("rooms", nargs="+", choices=data.ROOMS)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    joint.setup()
    raster = joint.Tiled(args.device)
    with np.load(args.decisions, allow_pickle=False) as sealed:
        for room in args.rooms:
            evaluate(args.work, room, args.folder/f"bridge_{room}.csv", sealed, raster)
