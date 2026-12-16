"""Inference-only interventions on the final choice and continuous solve."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments import s8_learn as trial
from experiments.s8_learn import data, door, eliminate


def parts(gram, base, net):
    """Each change is made after both learned blocks, before the common guard."""
    # The retained term contains both the price and the learned score offset.
    offset = net.logits-net.solution.gain
    weights = eliminate(gram, base.weights, net.damping)
    damping = eliminate(gram, net.weights, base.damping)
    price = gram.new_tensor(data.COUNTS)*door.BIRTH_COST
    no_offset = (net.solution.gain-price).masked_fill(~torch.isfinite(net.logits), -torch.inf)
    return {
        "choice_only": trial.decision(replace(base, logits=net.logits)),
        "motion_only": trial.decision(replace(net, logits=base.logits)),
        "no_offset": trial.decision(replace(net, logits=no_offset)),
        "unit_weights": trial.decision(replace(net, logits=weights.gain+offset, solution=weights)),
        "base_damping": trial.decision(replace(net, logits=damping.gain+offset, solution=damping)),
    }


@torch.inference_mode()
def run(work, output):
    nets = [(seed, net) for mode, seed, net in trial.models(work) if mode == "signed"]
    grams, legal = trial.tensors(np.load(work/"test.npz", allow_pickle=False))
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = None
        for i, key in enumerate(data.cases(False)):
            obs, truth = data.scene(key)
            gram, valid = grams[i:i+1], legal[i:i+1]
            empty = data.energy(obs, door.Edit())
            base = trial.analytic(gram, valid)
            decisions = []
            for seed, net in nets:
                pred = net(gram, valid)
                for mode, candidate in parts(gram, base, pred).items():
                    action, value = trial.verify(obs, candidate, empty)
                    decisions.append((seed, mode, candidate, action, value))
            refs = [door.view(truth.field, tx) for tx in door.QUERIES]
            before = torch.stack([door.view(obs.prior, tx).surface_depth for tx in door.QUERIES])
            ref_z = torch.stack([image.surface_depth for image in refs])
            correct = (before > 0) & ((before-ref_z).abs() <= .10)
            outcomes = {}
            for seed, mode, candidate, action, value in decisions:
                if action not in outcomes:
                    outcomes[action] = door.score(obs, truth, action, correct, refs)
                scene, pose, missing, shifted, anchor = key
                metrics = ("mask", "wrong10", "near10", "pose_err_mm", "old_err_mm", "rgb_mse")
                row = dict(scene=scene, pose=pose, missing=missing, shifted=shifted, anchor=anchor,
                           mode=mode, seed=seed, proposed=candidate.mask, reverted=int(action != candidate),
                           obs_loss=value, **{k: outcomes[action][k] for k in metrics})
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow({k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    run(args.work, args.output)
