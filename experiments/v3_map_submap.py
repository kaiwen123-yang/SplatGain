"""D7 diagnostic. Restrict D5 updates to actual C6 anchor-owned submaps.

Always render the full map for occlusion. Select whole submaps using only
recorded observation history. Never crop inactive Gaussians from evaluation.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import torch

from experiments.v3_map_fit import anchored, evaluate, pairs, save, setup, stamp
from experiments.v3_map_seed import checkpoint
from splatgain.v3_map import Keyframes, WindowAdam, parameters, schedule, evidence, snapshot


def memberships(data):
    """Last two submaps versus latest plus most supported earlier owner group."""
    uid = data["uid"]
    if len(uid) != len(np.unique(uid)):
        raise ValueError("invalid stable IDs")
    submap = data["submap"]
    groups = np.unique(submap)
    if len(groups) < 2:
        raise ValueError("need two or more submaps")
    last = groups[-1]
    # No assumption that UID equals array row after rollback.
    order = np.argsort(uid)
    support = data["support_ids"][data["indptr"][max(0, len(data["anchor"])-5)]:]
    loc = np.searchsorted(uid[order], support)
    if np.any(loc >= len(uid)):
        raise ValueError("unknown supporting ID")
    loc = order[loc]
    if not np.array_equal(uid[loc], support):
        raise ValueError("missing supporting ID")
    votes = np.array([(submap[loc] == g).sum() for g in groups[:-1]])
    most = groups[np.argmax(votes)] if votes.max() else groups[-2]
    return dict(D7A=np.isin(submap, groups[-2:]), D7S=np.isin(submap, [most, last]))


def fit(base, views, selected, steps):
    begin = stamp()
    window = Keyframes.from_frames(views)
    p = parameters(base)
    fixed = torch.as_tensor(~selected, device=window.K.device)
    original = {k: x[fixed].clone() for k, x in p.items()}
    ev = evidence(p["center"], window)
    op = WindowAdam(p, 5, ev)
    with torch.no_grad():
        for k in p:
            p[k][fixed] = original[k]
            op.prior[k][fixed] = original[k]
    op.active = ~fixed
    for indices in schedule(views, steps):
        loss = op.step(window.sample(indices))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite update")
    out = snapshot(base, p)
    # Quaternion round trips must leave all immutable host rows bitwise equal.
    for k, value in vars(out.field).items():
        value[~selected] = getattr(base.field, k)[~selected]
    changed = torch.zeros(len(selected), dtype=torch.bool)
    for k, value in vars(out.field).items():
        changed |= (value != getattr(base.field, k)).reshape(len(selected), -1).any(1)
    if changed[~selected].any() or not changed.any():
        raise ArithmeticError("nonlocal or empty update")
    return out, int(changed.sum()), 1000*(stamp()-begin)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--anchors", required=True, type=Path)
    p.add_argument("--folder", required=True, type=Path, help="original C6 + D5 run folder")
    a = p.parse_args()
    setup()
    packets, _ = pairs(a.root)
    model, frames = anchored(a.root, packets, a.anchors, a.folder)
    with np.load(a.anchors/"anchors.npz", allow_pickle=False) as data:
        masks, groups = memberships(data), data["submap"]
    stats = []
    for arm, selected in masks.items():
        out, changed, elapsed = fit(model, frames, selected, 32)
        checkpoint(a.folder/f"{arm}_k32.npz", out)
        row = dict(arm=arm, count=len(selected), active=int(selected.sum()), changed=changed,
                   groups=" ".join(map(str, np.unique(groups[selected]))), ms=elapsed,
                   old=model.fingerprint, new=out.fingerprint)
        print(row, flush=True)
        stats.append(row)
    save(a.folder/"submap_policy.csv", stats)
    evaluate(a.root, packets, a.folder, ["D0_k0", "D5_k32", "D7A_k32", "D7S_k32"], "submap", "cuda")
