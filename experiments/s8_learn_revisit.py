"""Post-hoc S8-C check: retain structure, relinearise and read the last timely edit."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments import s8_learn as trial
from experiments.s8_learn import data, door

DEADLINES = (30, 45, 60)
ARMS = ("analytic", "mlp", "plain", "signed")


def refine(obs, previous, value):
    """Lock the accepted mask. Keep a change only if ordinary fit improves."""
    J = door.jacobian(obs, previous)
    residual = obs.target-door.predict(obs, previous) + J @ [previous.camera, previous.old]
    dx = np.linalg.solve(J.T @ J + door.RIDGE*np.eye(2), J.T @ residual)
    candidate = door.Edit(previous.mask, *dx)
    loss = data.energy(obs, candidate)
    if not np.isfinite(loss):
        raise ValueError("non-finite candidate")
    return (candidate, loss) if loss < value else (previous, value)


def measured(obs, predict):
    """Real single-case CPU path, starting *after* the common packet is formed."""
    start = time.perf_counter_ns()
    gram, count = data.evidence(obs)
    pred = predict(torch.from_numpy(gram[None]).float(), torch.arange(len(data.MASKS))[None] < count)
    chosen = trial.decision(pred)
    initial = data.energy(obs, door.Edit())
    edit, loss = trial.verify(obs, chosen, initial)
    path = [(edit, loss, (time.perf_counter_ns()-start)*1.e-6)]
    for _ in range(2):
        edit, loss = refine(obs, edit, loss)
        path.append((edit, loss, (time.perf_counter_ns()-start)*1.e-6))
    return path


def prefix(times, deadline):
    """-1 means the incoming unmodified map is still visible."""
    return max((k for k, t in enumerate(times) if t <= deadline), default=-1)


def balanced_order(arms, i):
    shift = (i//2) % len(arms)
    ordered = arms[shift:] + arms[:shift]
    return ordered[::-1] if i % 2 else ordered


@torch.inference_mode()
def run(work, output):
    arms = [(mode, seed, fn) for mode, seed, fn in trial.models(work) if mode in ARMS]
    # Use training packets only for warmup.
    warm, _ = data.scene((8101, 1, 1, 1, "plus"))
    for _, _, fn in arms:
        measured(warm, fn)
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = None
        for i, key in enumerate(data.cases(False)):
            obs, truth = data.scene(key)
            paths = [(mode, seed, measured(obs, fn)) for mode, seed, fn in balanced_order(arms, i)]
            refs = [door.view(truth.field, t) for t in door.QUERIES]
            before = torch.stack([door.view(obs.prior, t).surface_depth for t in door.QUERIES])
            ref_z = torch.stack([image.surface_depth for image in refs])
            correct = (before > 0) & ((before-ref_z).abs() <= .10)
            outcomes = {}
            for mode, seed, path in paths:
                scene, pose, missing, shifted, anchor = key
                row = dict(scene=scene, pose=pose, missing=missing, shifted=shifted, anchor=anchor,
                           mode=mode, seed=seed, mask=path[0][0].mask)
                for j, (edit, loss, ms) in enumerate(path):
                    if edit.mask != row["mask"]:
                        raise AssertionError("refinement changed a discrete proposal")
                    if edit not in outcomes:
                        outcomes[edit] = door.score(obs, truth, edit, correct, refs)
                    row[f"t{j}_ms"] = ms
                    row[f"loss_{j}"] = loss
                    for k in ("wrong10", "near10", "rgb_mse", "pose_err_mm", "old_err_mm"):
                        row[f"{k}_{j}"] = outcomes[edit][k]
                for deadline in DEADLINES:
                    row[f"step_{deadline}"] = prefix([v[2] for v in path], deadline)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow({k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
            if (i+1) % 24 == 0:
                f.flush()
                print("replayed", i+1, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    run(args.work, args.output)


if __name__ == "__main__":
    main()
