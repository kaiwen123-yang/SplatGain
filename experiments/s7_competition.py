"""Synthetic door-frame experiment. Fit only to the noisy current and past views."""
import argparse
import csv
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.anisotropic import Gaussians, Pinhole, Rigid, render
from splatgain.competition import profile_edits


CAMERA = Pinhole(32, 16, 30., 30., 15.5, 7.5)
DTYPE = torch.float64
SEEDS = range(7001, 7025)
FOLLOWUP = range(7051, 7075)
REFRESH = range(7101, 7125)
HISTORY = -.22
ANCHORS = {"clean": HISTORY, "none": None, "biased": HISTORY + .05}
RECHECK = (*ANCHORS, "refit_clean", "refit_biased")
QUERIES = (-.40, .38)
RIDGE = .04
BIRTH_COST = .025
STEP = 1.e-5


@dataclass(frozen=True)
class Observation:
    prior: Gaussians
    proposals: tuple
    target: np.ndarray
    history: float | None
    screening_tx: float = 0.


@dataclass(frozen=True)
class Truth:
    field: Gaussians
    camera: float
    shift: float
    missing: bool


@dataclass(frozen=True)
class Edit:
    mask: int = 0
    camera: float = 0.
    old: float = 0.


def field(rows, start=0):
    """Rows store centre, scales, opacity logit and colour."""
    data = torch.tensor(rows, dtype=DTYPE)
    return Gaussians(torch.arange(start, start+len(data)), data[:, :3],
                     torch.eye(3, dtype=DTYPE).expand(len(data), 3, 3),
                     data[:, 3:6].log(), data[:, 6], data[:, 7:])


def scene(rng):
    # Movable right post, stationary left post, nearer occluder, textured
    # background, then the narrow trim. No joint solver sees the missing flag.
    x, z = rng.uniform(.20, .30), rng.uniform(1.45, 1.70)
    rows = [
        [x, 0., z, .062, .88, .02, 3., .77, .29, .12],
        [-.40, 0., z+.06, .065, .90, .02, 3., .72, .24, .13],
        [rng.uniform(.10, .28), rng.uniform(-.15, .15), .95,
         .032, .24, .02, 3., .12, .77, .24],
    ]
    for u, v in product(range(6), range(4)):
        rows.append([.76*(u-2.5), .63*(v-1.5), rng.uniform(3., 3.2),
                     .54, .46, .03, 2., *rng.uniform(.1, .7, 3)])
    rows.append([x + rng.uniform(.105, .175), 0., z-.035,
                 rng.uniform(.036, .052), .84, .02, 2.8, .82, .63, .14])
    return field(rows)


def view(model, tx):
    pose = Rigid(torch.eye(3, dtype=DTYPE), torch.tensor([tx, 0., 0.], dtype=DTYPE))
    return render(model, pose, CAMERA)


def features(image):
    return np.concatenate((image.rgb.numpy().ravel(), image.depth_moment.numpy().ravel()/3))


def proposals(prior, rgb, depth, tx=0.):
    """Back-project up to two newly exposed vertical runs in the current camera."""
    before = view(prior, tx).surface_depth.numpy()
    novel = (depth > 1.15) & (depth < 2.10) & ((before == 0) | (depth < before - .10))
    columns = np.flatnonzero(novel.sum(axis=0) >= 3)
    if not len(columns):
        return ()
    runs = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    runs.sort(key=lambda cols: -int(novel[:, cols].sum()))
    result = []
    for run in runs[:2]:
        y, local = np.nonzero(novel[:, run])
        u = run[local]
        z = np.median(depth[y, u])
        x = (u.mean()-CAMERA.cx)*z/CAMERA.fx
        color = np.median(rgb[y, u], axis=0).clip(0, 1)
        result.append((x, 0., z, .045, .84, .02, 2.8, *color))
    return tuple(result)


def sample(seed, pose, missing, shifted, history, refresh=False):
    """All eight conditions share scene, noise and potential perturbations."""
    rng = np.random.default_rng(seed)
    world = scene(rng)
    delta = rng.choice([-1., 1.], size=2) * rng.uniform(.045, .085, 2)
    tx, bias = delta * [pose, shifted]
    prior = Gaussians(**{k: v[:-1].clone() if missing else v.clone()
                         for k, v in vars(world).items()})
    prior.center[0, 0] += bias
    current = view(world, tx)
    y = features(current)
    y += rng.normal(0., .008, y.shape)
    depth = current.surface_depth.numpy()
    noisy = np.where(depth > 0, depth + rng.normal(0., .004, depth.shape), 0.)
    tx_screen = register_left(prior, y, 0.) if refresh else 0.
    candidates = proposals(prior, y[:current.rgb.numel()].reshape(current.rgb.shape), noisy, tx_screen)
    if history is not None:
        past = features(view(world, HISTORY))
        y = np.concatenate((y, past + rng.normal(0., .008, past.shape)))
    return Observation(prior, candidates, y, history, tx_screen), Truth(world, tx, bias, bool(missing))


def edited(obs, edit):
    original = obs.prior
    center = original.center.clone()
    center[0, 0] += edit.old
    result = replace(original, center=center)
    if edit.mask:
        born = field([p for j, p in enumerate(obs.proposals) if edit.mask & (1 << j)],
                     start=int(original.ids.max())+1)
        # Frozen camera-coordinate proposals move in world space as the pose changes.
        born.center[:, 0] -= edit.camera
        result = Gaussians(**{k: torch.cat((v, getattr(born, k)))
                              for k, v in vars(result).items()})
    return result


def predict(obs, edit):
    model = edited(obs, edit)
    now = features(view(model, edit.camera))
    if obs.history is None:
        return now
    return np.concatenate((now, features(view(model, obs.history))))


def jacobian(obs, edit):
    columns = []
    for k in ("camera", "old"):
        x = getattr(edit, k)
        plus = predict(obs, replace(edit, **{k: x+STEP}))
        minus = predict(obs, replace(edit, **{k: x-STEP}))
        columns.append((plus-minus)/(2*STEP))
    return np.column_stack(columns)


def register_left(prior, target, initial):
    """Diagnostic assumption: the leftmost ten columns have a stable reference."""
    patch = np.indices((CAMERA.height, CAMERA.width))[1].ravel() < 10
    support = np.r_[np.repeat(patch, 3), patch]
    target = target[support]

    def project(shift):
        return features(view(prior, initial+shift))[support]

    delta = 0.
    for _ in range(3):
        column = (project(delta+STEP) - project(delta-STEP))/(2*STEP)
        error = target - project(delta)
        delta += (column @ error - RIDGE*delta) / (column @ column + RIDGE)
    return initial+delta


def refit_history(obs):
    if obs.history is None:
        raise ValueError("cannot register an absent history")
    past = obs.target[len(obs.target)//2:]
    return replace(obs, history=register_left(obs.prior, past, obs.history))


def rank_routes(obs, at, J, step):
    """Pick one nonempty mask to refit. Price each complete mask once."""
    masks = range(1, 2**len(obs.proposals))
    if not masks:
        return {f"direct{step}": 0, f"profile{step}": 0}
    base = predict(obs, at)
    B = np.column_stack([predict(obs, replace(at, mask=m))-base for m in masks])
    r = obs.target - base
    price = BIRTH_COST*np.array([m.bit_count() for m in masks])
    raw_gain = B.T @ r - .5*(B*B).sum(axis=0)
    # Fit the absolute correction x. At x_j the affine intercept is f(x_j)-J x_j.
    profile = profile_edits(r + J @ [at.camera, at.old], J, B, np.eye(len(masks)),
                            [RIDGE, RIDGE])
    return {f"direct{step}": int(np.argmax(raw_gain-price))+1,
            f"profile{step}": int(np.argmax(profile.gain-price))+1}


def solve(obs, followup=False, cross=False):
    """Freeze all decisions before consulting the world or either query view."""
    losses = {}

    def cost(edit):
        if edit not in losses:
            error = obs.target - predict(obs, edit)
            penalty = RIDGE * (edit.camera**2 + edit.old**2)
            losses[edit] = .5*(error @ error + penalty) + BIRTH_COST*edit.mask.bit_count()
        return losses[edit]

    def choose(options):
        return min(options, key=cost)

    keep = Edit()
    m = len(obs.proposals)
    masks = range(2**m)
    actions = np.array([[(mask >> j) & 1 for j in range(m)] for mask in masks])
    base = predict(obs, keep)
    residual = obs.target - base
    A = jacobian(obs, keep)
    B = np.empty((len(base), m))
    for j in range(m):
        B[:, j] = predict(obs, Edit(1 << j)) - base
    profile = profile_edits(residual, A, B, actions, [RIDGE, RIDGE])
    profiled = [Edit(mask, *profile.correction[mask]) for mask in masks]
    raw = profiled[np.argmax(profile.gain - BIRTH_COST*actions.sum(axis=1))]
    continuous = profiled[0]
    camera, old = (A.T @ residual) / ((A*A).sum(axis=0) + RIDGE)
    plans = dict(
        keep=keep, camera=Edit(camera=camera), old=Edit(old=old),
        birth=choose(Edit(mask) for mask in masks), continuous=continuous,
        sequential=choose(replace(continuous, mask=mask) for mask in masks),
        schur=raw, checked=choose([keep, continuous, raw]),
        checked_all=choose([keep, *profiled]),
    )

    # Stronger external solver. Differentiate the entire renderer in each
    # discrete branch, including the pose-dependent inverse projection.
    routes = rank_routes(obs, keep, A, 0) if followup else {}
    paths = []
    for mask in masks:
        path = [Edit(mask)]
        for step in range(3):
            prev = path[-1]
            if step == 0 and mask == 0:
                path.append(continuous)
                continue
            J = jacobian(obs, prev)
            if followup and mask == 0 and step == 2:
                routes.update(rank_routes(obs, prev, J, 2))
            r = obs.target - predict(obs, prev) + J @ [prev.camera, prev.old]
            x = np.linalg.solve(J.T @ J + RIDGE*np.eye(2), J.T @ r)
            path.append(Edit(mask, *x))
        paths.append(path)
    plans["branch1"] = choose(e for path in paths for e in path[:2])
    no_birth = choose(paths[0])
    plans["sequential3"] = choose(replace(no_birth, mask=mask) for mask in masks)
    plans["branch3"] = choose(e for path in paths for e in path)
    if cross:
        # Freeze either menu choice, then transplant the continuous solver.
        # Keep that mask even if doing so gives a worse observation loss.
        seq, joint = plans["sequential3"], plans["branch3"]
        plans = dict(sequential3=seq, sequential_refit=choose(paths[seq.mask]),
                     branch_shared=replace(no_birth, mask=joint.mask), branch3=joint)
    elif followup:
        # Offline replay of a common branch budget. Never use the other paths
        # to rank proposals. Selecting no birth remains feasible after the fit.
        plans = {k: plans[k] for k in ("sequential3", "branch3")}
        plans["continuous3"] = no_birth
        for name, mask in routes.items():
            plans[name] = choose([no_birth, *paths[mask]])
    # Save the finite menu, including rejected and single-variable solutions,
    # for a separate hindsight ceiling over these proposals only.
    for edit in plans.values():
        cost(edit)
    return plans, losses, routes


def score(obs, truth, edit, before, refs):
    model = edited(obs, edit)
    images = [view(model, tx) for tx in QUERIES]
    trial = torch.stack([v.surface_depth for v in images])
    ref = torch.stack([v.surface_depth for v in refs])
    valid = ref > 0
    correct = (trial > 0) & ((trial-ref).abs() <= .10)
    rgb = torch.stack([a.rgb-b.rgb for a, b in zip(images, refs)])
    born = model.center[len(obs.prior.ids):]
    matched = truth.missing and bool(((born-truth.field.center[-1]).norm(dim=1) <= .05).any())
    return dict(
        mask=edit.mask, est_tx_mm=edit.camera*1000, est_old_mm=edit.old*1000,
        pose_err_mm=abs(edit.camera-truth.camera)*1000, old_err_mm=abs(edit.old+truth.shift)*1000,
        births=len(born), unmatched=len(born)-int(matched), omitted=int(truth.missing and not matched),
        valid=int(valid.sum()), wrong10=int((valid & ~correct).sum()),
        near10=int((valid & (trial > 0) & (trial < ref-.10)).sum()),
        far10=int((valid & (trial > ref+.10)).sum()), no_hit=int((valid & (trial == 0)).sum()),
        repaired=int((valid & ~before & correct).sum()), harmed=int((valid & before & ~correct).sum()),
        wrong5=int((valid & ((trial == 0) | ((trial-ref).abs() > .05))).sum()),
        rgb_mse=float(rgb.square().mean()),
    )


def run_case(seed, pose, missing, shifted, anchor, followup=False, cross=False, refresh=None):
    obs, truth = sample(seed, pose, missing, shifted, ANCHORS[anchor.removeprefix("refit_")],
                        refresh=bool(refresh))
    if anchor.startswith("refit_"):
        obs = refit_history(obs)
    plans, losses, routes = solve(obs, followup, cross)
    refs = [view(truth.field, tx) for tx in QUERIES]
    base = torch.stack([view(obs.prior, tx).surface_depth for tx in QUERIES])
    before = (base > 0) & ((base-torch.stack([v.surface_depth for v in refs])).abs() <= .10)
    evaluate = dict.fromkeys(plans.values()) if followup or cross else losses
    outcomes = {e: score(obs, truth, e, before, refs) for e in evaluate}
    extra = {}
    if cross:
        # Purely retrospective. Does the frozen menu contain a matching centre
        # if camera translation is repaired exactly, irrespective of selection?
        all_births = Edit((1 << len(obs.proposals)) - 1, camera=truth.camera)
        proposed = edited(obs, all_births).center[len(obs.prior.ids):]
        reachable = int(((proposed-truth.field.center[-1]).norm(dim=1) <= .05).any())
        extra["match_at_true_tx"] = reachable if missing else ""
        if refresh is not None:
            extra.update(refresh=int(refresh), screening_err_mm=abs(obs.screening_tx-truth.camera)*1000)
    elif followup:
        extra["history_bias_mm"] = "" if obs.history is None else (obs.history-HISTORY)*1000
    else:
        plans["oracle10"] = min(outcomes, key=lambda e: (outcomes[e]["wrong10"], losses[e]))
    for arm, edit in plans.items():
        if cross or followup:
            metrics = ("mask", "pose_err_mm", "old_err_mm", "unmatched", "omitted",
                       "wrong10", "near10", "repaired", "harmed", "rgb_mse")
            fields = (dict(**extra, proposed=len(obs.proposals), arm=arm, attempted=routes.get(arm, ""))
                      if followup else dict(proposed=len(obs.proposals), **extra, arm=arm))
            yield dict(seed=seed, pose=pose, missing=missing, shifted=shifted, anchor=anchor,
                       **fields, loss=losses[edit],
                       **{k: outcomes[edit][k] for k in metrics})
            continue
        yield dict(seed=seed, pose=pose, missing=missing, shifted=shifted, anchor=anchor,
                   tx_mm=truth.camera*1000, bias_mm=truth.shift*1000, proposed=len(obs.proposals),
                   menu=len(losses), arm=arm, loss=losses[edit], **outcomes[edit])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--followup", action="store_true", help="new seeds, anchor and branch controls")
    mode.add_argument("--cross", action="store_true", help="transplant mask and continuous solver")
    mode.add_argument("--refresh", action="store_true", help="vary only pose used to form proposals")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    seeds = FOLLOWUP if args.followup else REFRESH if args.refresh else SEEDS
    anchors = RECHECK if args.followup else ("clean", "none") if args.refresh else ANCHORS
    screens = (False, True) if args.refresh else (None,)
    with args.output.open("x", newline="", encoding="utf-8") as fh:
        writer = None
        for seed in seeds:
            for pose, missing, shifted, anchor, screen in product((0, 1), (0, 1), (0, 1), anchors, screens):
                for row in run_case(seed, pose, missing, shifted, anchor, followup=args.followup,
                                    cross=args.cross or args.refresh, refresh=screen):
                    if writer is None:
                        writer = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow({k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                                     for k, v in row.items()})
            fh.flush()
            print(f"finished scene {seed}", flush=True)


if __name__ == "__main__":
    main()
