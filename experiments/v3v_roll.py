"""Matched 15-step forks on states actually visited by a frozen 3-D Gaussian writer.

Run from the project worktree. The incoming map and source ledger are shared
until the first intervention. No query image, target pose or future input enters x.
"""
from pathlib import Path
from hashlib import sha256
import sys
import os
import time

import cv2
import numpy as np
import torch

from experiments.v3u_follow import H, forward
from experiments.v3u_forks import (
    DATA, PUB as PREVIOUS, SCENES, TRAIN, SeedMap, Ledger, Origins, append, apply,
    packet, commit_sources, sequence, read, publish, camera, settle, region_delta
)
from experiments.v3u_stream import decide, proposals
from splatgain.v3u_learn import Continuous
from splatgain.v3u_local import encode, NAMES
from splatgain.v3r_policy import fit, charge
from experiments.v3p_protocol import digest

BANK = DATA / "causal"
HIST = Path(os.environ["VU"]) / "run"
PUB = PREVIOUS.parent / "v3v"


def key():
    paths = [Path(__file__), PREVIOUS / "models.csv", PREVIOUS / "seals.csv",
             Path(__file__).with_name("v3u_follow.py"), Path(__file__).with_name("v3u_forks.py"),
             PREVIOUS.parents[1] / "src/splatgain/v3u_local.py"]
    return sha256("".join(digest(p) for p in paths).encode()).hexdigest()


def inherited(arm, seed=11):
    model = HIST / "fit" / f"{arm}_{seed}/model.pt"
    match, = [r for r in read(PREVIOUS / "models.csv")
              if r["arm"] == arm and int(r["seed"]) == seed]
    assert digest(model) == match["model"]
    net = Continuous(arm)
    net.load_state_dict(torch.load(model, mmap=True, weights_only=True, map_location="cpu"))
    net.tau = float(match["threshold"])
    net.variant = arm
    return net.eval().cuda()


def slots(n, count):
    valid = np.arange(1, n - 15, 2)
    if len(valid) < count:
        raise ValueError("not enough complete, chronologically valid decisions")
    return valid[np.linspace(0, len(valid) - 1, count, dtype=int)].tolist()


def compare(results):
    labels, traces, unique = [], [], []
    for h in H:
        label = [region_delta(results[0][h][0], r[h][0]) for r in results]
        labels.append(torch.stack(label))
        traces.append([list(r[h][1]) for r in results])
        correct = np.stack([r[h][0][0] for r in results])
        edge = results[0][h][0][2]
        total = correct.sum(0)
        unique.append(np.stack([((total == 1) & correct & where).sum(1)
                                for where in (edge, ~edge)], 1))
    y = torch.stack(labels, 1)
    assert y.shape == (8, 4, 2, 5) and not y[0, ..., :3].any()
    assert torch.equal(y[..., 3:], y[:1, ..., 3:].expand_as(y[..., 3:]))
    assert all(len(traces[i][0]) == (h - 3)//2 for i, h in enumerate(H))
    return y, traces, torch.from_numpy(np.stack(unique, 1))


def branch(state, p, arg, guard, book, ledger, later, net, chosen, kept, pose):
    (plans, allow), params = arg[:2]
    features = encode(p, arg)
    assert all(x.isfinite().all() for x in features.values())
    assert not params.any()
    memo, effects, actions = {}, [], []
    for j, plan in enumerate(plans):
        assert charge(plan) == 64
        keep, out, *_ = settle(state, p, guard, plan, params[j], plans[0],
                               later[0][1], later[1][1], True)
        if j == chosen:
            assert torch.equal(keep, kept)
            assert np.array_equal(out["pose"].numpy(), pose)
        fingerprint = keep.numpy().tobytes()
        if fingerprint not in memo:
            memo[fingerprint] = forward(state, p, out, ledger, book, later, net)
        effects.append(memo[fingerprint])
        actions.append(keep)
    y, traces, unique = compare(effects)
    assert bool(allow[0]) and bool(allow[chosen])
    return dict(x=features, y=y, future=traces, unique=unique, feasible=allow,
                kept=torch.stack(actions).to(torch.int8), plans=plans.to(torch.int8), outcomes=len(memo))


@torch.inference_mode()
def make(s, rank, workers, limit=0):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.037)
    assert s in SCENES and 0 <= rank < workers
    net = inherited("joint")
    stamp, seq = sequence(s)
    sequence_rows = list(seq.items())
    todo = slots(len(seq), 96 if s in TRAIN else 8)[rank::workers]
    if limit:
        todo = todo[:limit]
    d = BANK / s
    d.mkdir(exist_ok=True, parents=True)
    sig = key()
    history = HIST / "maps" / s / "joint_11"
    info, = read(history / "sealed.csv")
    assert stamp == info["track_sha"] and digest(history / "edit.npz") == info["edit"]
    assert digest(history / "events.csv") == info["log"]
    events = read(history / "events.csv")
    with np.load(history / "edit.npz") as ref:
        old = {k: ref[k] for k in ("kept", "pose", "actions")}
    state = SeedMap(max_additions=3072)
    ledger, book = Ledger(), Origins()
    i, fr = sequence_rows[0]
    state = append(state, ledger, book, i, fr)
    previous = fr
    for t in range(1, max(todo) + 1, 2):
        start = time.monotonic()
        r = t // 2
        i, fr = sequence_rows[t]
        later = sequence_rows[t+1:t+16]
        assert len(later) == 15 and all(z[0] > i for z in later)
        mid = later[0][1]
        before = state
        state = append(before, ledger, book, i, fr)
        p, w, g = packet(before, state, ledger, book, fr, previous, mid)
        source = sha256(p.x["ids"].numpy().tobytes() + p.src.numpy().tobytes()).hexdigest()
        assert events[r]["source"] == source and int(events[r]["index"]) == i
        keep = torch.tensor(old["kept"][r], dtype=torch.long)
        assert charge(keep) == 48
        if t in todo:
            path = d / f"{t}.pt"
            if path.is_file():
                check = torch.load(path, weights_only=True, map_location="cpu")
                assert check["key"] == sig and check["prefix"] == state.fingerprint and check["source"] == source
            else:
                args = proposals(p, fr, mid, w, g)
                plan, _, j, *_ = decide(p, net, fr, mid, w, g, "joint", shared=args)
                assert NAMES[j] == events[r]["selected"] and np.array_equal(plan.numpy(), old["actions"][r])
                origin = state.fingerprint
                obj = branch(state, p, args, g, book, ledger, later, net, j, keep, old["pose"][r])
                assert state.fingerprint == origin
                tmp = path.with_suffix(".partial")
                torch.save(dict(**obj, key=sig, scene=s, index=i, t=t, prefix=origin,
                                source=source, previous=j, track=stamp, later=[n for n, _ in later]), tmp)
                tmp.replace(path)
                print("fork", s, rank, t, i, j, obj["outcomes"], round(time.monotonic()-start, 2), flush=True)
        out = fit(p, "ddd", keep, torch.zeros(102, 9), g)
        assert np.array_equal(out["pose"].numpy(), old["pose"][r])
        state = apply(state, p.x, out)
        commit_sources(ledger, book, p.x, out)
        previous = camera(mid, out["delta"])
        state = append(state, ledger, book, later[0][0], previous)
    print("complete", s, rank, len(todo), flush=True)


if __name__ == "__main__":
    make(sys.argv[1], *map(int, sys.argv[2:]))
