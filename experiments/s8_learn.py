"""Fit S8-C on simulator training seeds and replay hard decisions on new seeds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments import s8_learn_data as data
from experiments.s8_learn_data import door, COUNTS, MASKS, SCALE
from splatgain.learned_profile import ProfileNet, Prediction, eliminate, fit_loss

SEEDS = (11, 29, 47)
MODES = ("mlp", "plain", "signed")
STEPS, BATCH = 240, 32


def tensors(arrays):
    gram = torch.from_numpy(arrays["gram"]).float()
    legal = torch.arange(len(MASKS))[None] < torch.from_numpy(arrays["count"])[:, None]
    return gram, legal


def analytic(gram, legal):
    n, groups = gram.shape[:2]
    weights = gram.new_ones(n, groups)
    damping = gram.new_full((n, 2), door.RIDGE*SCALE**2)
    solution = eliminate(gram, weights, damping)
    logits = solution.gain - door.BIRTH_COST*gram.new_tensor(COUNTS)
    return Prediction(logits.masked_fill(~legal, -torch.inf), solution, weights, damping)


def fit_model(mode, seed, train):
    gram, legal = tensors(train)
    dx = torch.from_numpy(train["dx"]).float()
    target = torch.from_numpy(train["target"]).long()
    torch.manual_seed(seed)
    model = ProfileNet(mode, COUNTS)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = torch.Generator().manual_seed(1000+seed)
    batches = torch.randint(len(gram), size=(STEPS, BATCH), generator=rng)

    @torch.no_grad()
    def evaluate():
        pred = model(gram, legal)
        total, selection, motion = fit_loss(pred, target, dx)
        return dict(loss=float(total), selection=float(selection), motion=float(motion),
                    accuracy=float((pred.logits.argmax(-1) == target).float().mean()))

    start = time.perf_counter()
    initial = evaluate()
    for ids in batches:
        opt.zero_grad(set_to_none=True)
        loss, _, _ = fit_loss(model(gram[ids], legal[ids]), target[ids], dx[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    final = evaluate()
    seconds = time.perf_counter()-start
    digest = hashlib.sha256()
    for t in model.state_dict().values():
        digest.update(t.detach().numpy().tobytes())
    stats = dict(parameters=sum(p.numel() for p in model.parameters()), before=initial,
                 after=final, seconds=seconds, weight_sha256=digest.hexdigest())
    return model.eval(), stats


def fit_all(work):
    train = np.load(work/"train.npz", allow_pickle=False)
    if len(train["gram"]) != len(list(data.cases(True))):
        raise ValueError("incomplete training split")
    stats = {}
    for seed in SEEDS:
        for mode in MODES:
            key = f"{mode}_{seed}"
            model, stats[key] = fit_model(mode, seed, train)
            with (work/f"{key}.pt").open("xb") as f:
                torch.save(model.state_dict(), f)
            print(key, stats[key]["after"], flush=True)
    with (work/"fits.json").open("x", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


def models(work):
    yield "analytic", 0, analytic
    for seed in SEEDS:
        for mode in MODES:
            net = ProfileNet(mode, COUNTS)
            net.load_state_dict(torch.load(work/f"{mode}_{seed}.pt", weights_only=True))
            net.eval()
            yield mode, seed, net
            if mode == "signed":
                for route in ("off", "wrong", "history"):
                    yield route, seed, lambda g, l, m=net, r=route: m(g, l, r)


def decision(pred):
    i = int(pred.logits[0].argmax())
    dx = (pred.solution.correction[0, i]*SCALE).tolist()
    return door.Edit(MASKS[i], *dx)


def verify(obs, edit, base_loss):
    """Every arm may revert using the ordinary unweighted observation loss."""
    value = data.energy(obs, edit)
    if not np.isfinite(value):
        raise ValueError("non-finite observation loss")
    return (edit, value) if value <= base_loss else (door.Edit(), base_loss)


def percentiles(xs):
    return dict(median_ms=float(np.median(xs)), p95_ms=float(np.percentile(xs, 95)),
                mean_ms=float(np.mean(xs)), count=len(xs))


@torch.inference_mode()
def replay(work, output):
    test = np.load(work/"test.npz", allow_pickle=False)
    expensive = np.load(work/"reference.npz", allow_pickle=False)
    gram, legal = tensors(test)
    cases = list(data.cases(False))
    if not len(cases) == len(gram) == len(expensive["choices"]):
        raise ValueError("incomplete held split")
    methods = list(models(work))
    for _, _, fn in methods:
        for i in range(12):
            decision(fn(gram[i:i+1], legal[i:i+1]))
    timings, verify_ms, combined = {}, [], {}
    with (output/"learn.csv").open("x", newline="", encoding="utf-8") as f:
        writer = None
        for i, key in enumerate(cases):
            obs, truth = data.scene(key)
            if len(data.legal(obs)) != int(legal[i].sum()):
                raise AssertionError("candidate count changed")
            base = door.Edit()
            base_loss = data.energy(obs, base)
            mask, camera, old = expensive["choices"][i]
            external = door.Edit(int(mask), camera, old)
            plans = [("keep", 0, base, base, base_loss),
                     ("branch3", 0, external, external, data.energy(obs, external))]
            # Reverse case order of execution, retaining exactly the same inputs.
            for mode, seed, fn in (methods if i % 2 == 0 else reversed(methods)):
                start = time.perf_counter()
                proposal = decision(fn(gram[i:i+1], legal[i:i+1]))
                mid = time.perf_counter()
                action, cost = verify(obs, proposal, base_loss)
                end = time.perf_counter()
                timings.setdefault(mode, []).append(1.e3*(mid-start))
                verify_ms.append(1.e3*(end-mid))
                elapsed = test["evidence_ms"][i] + 1.e3*(end-start)
                combined.setdefault(mode, []).append(elapsed)
                plans.append((mode, seed, proposal, action, cost))

            # All edits are sealed before any query is constructed.
            refs = [door.view(truth.field, tx) for tx in door.QUERIES]
            old_z = torch.stack([door.view(obs.prior, tx).surface_depth for tx in door.QUERIES])
            ref_z = torch.stack([v.surface_depth for v in refs])
            before = (old_z > 0) & ((old_z-ref_z).abs() <= .10)
            outcomes = {}
            for mode, seed, proposal, action, cost in plans:
                if action not in outcomes:
                    outcomes[action] = door.score(obs, truth, action, before, refs)
                result = outcomes[action]
                scene, pose, missing, shifted, anchor = key
                row = dict(scene=scene, pose=pose, missing=missing, shifted=shifted, anchor=anchor,
                           alternatives=int(legal[i].sum()), mode=mode, seed=seed, proposed=proposal.mask,
                           reverted=int(proposal != action), obs_loss=cost, **result)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow({k: f"{v:.9g}" if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})
            if (i+1) % 48 == 0:
                print("evaluated", i+1, flush=True)

    return dict(evidence=percentiles(test["evidence_ms"]), branch3=percentiles(expensive["reference_ms"]),
                verify=percentiles(verify_ms), forward={k: percentiles(v) for k, v in timings.items()},
                summed={k: percentiles(v) for k, v in combined.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="score frozen weights instead of fitting")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output is None:
        fit_all(args.work)
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        fits = json.loads((args.work/"fits.json").read_text(encoding="utf-8"))
        timing = replay(args.work, args.output)
        stats = dict(steps=STEPS, batch=BATCH, fits=fits, timing=timing)
        with (args.output/"learn.json").open("x", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
