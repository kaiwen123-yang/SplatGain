"""Tiny closed-world paired insertion benchmark. No real RGB-D or GPU required."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.decision import (CORRECT, NEAR, decide, feasible, first_hit, gains,
                                transitions, update_price)

# Two thin foreground patches. Inputs are in the acquisition camera.
# The independent evaluation camera has known calibration, z is optical depth.
CENTERS = np.array([[-.22, -.11], [.21, .12]])
Z = 1.6
FOCAL = 74.
Y, X = np.indices((24, 40))
GRID = np.stack(((X - 19.5) * Z / FOCAL, (Y - 11.5) * Z / FOCAL), -1)
MODES = np.array([[-1., .75], [0., 0.], [1., -.75]])
ACTIONS = tuple((patch, k) for patch in range(2) for k in range(3))
COSTS = [1] * len(ACTIONS)
BUDGET = 2


def transform(points, poses):
    """Apply shared z rotation and x translation to points on the Z plane."""
    poses = np.asarray(poses, float)
    a = poses[..., 0] * .06
    r = np.stack([np.cos(a), -np.sin(a), np.sin(a), np.cos(a)], -1)
    return (points @ r.reshape(a.shape + (2, 2)).swapaxes(-1, -2)
            + np.stack((poses[..., 1] * .05, np.zeros_like(a)), -1)[..., None, :])


def reference(poses):
    """Hard rectangular thin surfaces, not the candidate Gaussian footprints."""
    points = transform(CENTERS, poses)
    d = GRID[None, :, :, None, :] - points[:, None, None, :, :]
    on_patch = (np.abs(d) <= [.033, .087]).all(-1).any(-1)
    return np.where(on_patch, Z, 2.8)


def splat_maps():
    """Fixed camera, known background and one partial old foreground sample."""
    points = transform(CENTERS, MODES)
    centers = np.array([points[k, patch] for patch, k in ACTIONS])
    d = GRID[:, :, None, :] - centers
    alpha = .87 * np.exp(-.5 * ((d / [.031, .083])**2).sum(-1))
    old = .74 * np.exp(-.5 * (((GRID - CENTERS[0]) / [.021, .044])**2).sum(-1))
    maps = {}
    for ids, _ in feasible(COSTS, BUDGET):
        weights = np.concatenate([old[..., None], alpha[..., list(ids)],
                                  np.ones_like(old[..., None])], -1)
        maps[ids] = first_hit([Z] * (1 + len(ids)) + [2.8], weights)
    return maps


def outcomes(maps, poses):
    """Each row is a common scene hypothesis for every joint action."""
    truth = reference(poses)
    old_correct = np.abs(maps[()] - truth) <= .10
    result = {}
    for ids, depth in maps.items():
        correct = np.abs(depth - truth) <= .10
        result[ids] = np.stack([(~old_correct & correct).mean((1, 2)),
                                (old_correct & ~correct).mean((1, 2))], 1)
    return result


def draws(cues, n, rng):
    """Hidden truth distribution, used for evaluation only."""
    sign = 2. * (rng.random((len(cues), n, 1)) < .5 + .3 * cues[:, None, None]) - 1.
    return sign * [1., -.75] + cues[:, None, None] * [.15, .20] + .18 * rng.standard_normal(sign.shape[:-1] + (2,))


def learned_draws():
    """Optional CPU experiment. Fit on independent data, then freeze, 79 samples/cue."""
    import torch
    from flow_toy import CUES, M, data, fit, baselines, integrate
    torch.set_num_threads(1)
    train = data(1024, 911)
    field = fit(*train[:2])
    g = torch.Generator().manual_seed(1728)
    cue = torch.tensor(CUES).reshape(3, 1).float()
    z = torch.randn(3, M, 2, generator=g)
    u = torch.rand(3, M, 1, generator=g)
    with torch.no_grad():
        normal, mixture = baselines(train, cue, z, u)
        d = {"gaussian": normal, "label_mix": mixture}
        for steps in (4, 16):
            d[f"flow_{steps}"] = integrate(field, z, cue[:, None].expand(-1, M, -1), steps)
        return {k: v.numpy() for k, v in d.items()}


def choose(maps, scenarios, risk):
    table = outcomes(maps, scenarios)
    return decide(COSTS, BUDGET, table.__getitem__, beta=.8, penalty=risk).ids


def summarize(maps, chosen, truth_maps):
    counts = sum(transitions(maps[()], maps[a], ref) for a, ref in zip(chosen, truth_maps, strict=True))
    g, h = gains(counts)
    p = counts / counts.sum()
    return dict(coverage=float(p[:, CORRECT].sum()), recovered=g, damaged=h,
                net=g-h, too_near=float(p[:, NEAR].sum()), counts=counts.tolist(),
                mean_actions=float(np.mean([len(a) for a in chosen])))


def run(learned=False):
    cues = np.array([-1., 0., 1.])
    maps = splat_maps()
    scenarios = dict(nominal=np.zeros((3, 1, 2)))
    calibration = draws(cues, 256, np.random.default_rng(606))
    scenarios["empirical"] = calibration
    if learned:
        scenarios.update(learned_draws())
    # No evaluation examples are available to the policy.
    selections = {key + suffix: [choose(maps, sample, penalty) for sample in sets]
                  for key, sets in scenarios.items()
                  for penalty, suffix in [(0., "_mean"), (1., "_risk")]}
    rng = np.random.default_rng(1423)
    truth = draws(cues, 96, rng).reshape(-1, 2)
    truth_maps = reference(truth)
    report = {}
    report["skip"] = summarize(maps, [()] * len(truth), truth_maps)
    report["random"] = summarize(maps, [tuple(sorted(rng.choice(6, 2, replace=False).tolist()))
                                       for _ in truth], truth_maps)
    for key, actions in selections.items():
        report[key] = summarize(maps, [x for x in actions for _ in range(96)], truth_maps)
        report[key]["ids_by_cue"] = actions
    hindsight = outcomes(maps, truth)
    choices = [min(hindsight, key=lambda k: (hindsight[k][i, 1] - hindsight[k][i, 0], len(k), k))
               for i in range(len(truth))]
    report["hindsight"] = summarize(maps, choices, truth_maps)
    return dict(protocol="paired-scene-v1", cases=len(truth), rays_per_case=X.size,
                max_insertions=BUDGET, subsets=len(maps), calibration_seed=606,
                test_seed=1423, cues=cues.tolist(), methods=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned", action="store_true", help="fit the optional CPU pose samplers")
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args()
    report = run(args.learned)
    print("method                 coverage  recovered  damaged       net    points")
    for key, row in report["methods"].items():
        print(f"{key:22s} {row['coverage']:8.3%} {row['recovered']:9.3%} "
              f"{row['damaged']:8.3%} {row['net']:+9.3%} {row['mean_actions']:7.2f}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
