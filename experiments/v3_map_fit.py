"""D1-D7 end-of-sequence refits. Each arm starts from an identical SeedMap.

Only the last map is optimized here. Past keyframes are sampled by a fixed
schedule. Actual online propagation is a separate experiment. All optimisation
inputs are standard map observations. Held-out views are loaded after sealing.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import gc
import numpy as np
import torch

from experiments.v3_map_seed import (
    Tiled, SeedMap, arrays, checkpoint, observation, pairs, queries, read, save,
    score_series, seed, setup,
)
from splatgain.v3_map import (
    Keyframes, WindowAdam, evidence, parameters, schedule, snapshot,
)


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


def prepare(model, window, arm, edits="all"):
    p, counts = parameters(model), model.counts
    ev = evidence(p["center"], window) if arm >= 5 else None
    raw = dict(pruned=0, merged=0, split=0, born=0)
    identity = None
    if arm >= 6:
        from splatgain.v3_map_edits import restructure
        p, counts, identity, raw = restructure(p, counts, ev, window, edits)
        ev = evidence(p["center"], window)
    solver = WindowAdam(p, arm, ev)
    info = dict(**raw, active=len(counts) if solver.active is None else int(solver.active.sum()),
                contradicted=int((ev.conflict > 0).sum()) if ev is not None else 0)
    return solver, counts, identity, info


def refit(model, window, batches, arm, steps, folder, name, edits="all"):
    """Time solver setup, actual Adam steps and host materialization separately."""
    torch.cuda.reset_peak_memory_stats()
    prefix = model.fingerprint
    start = stamp()
    opt, counts, identity, info = prepare(model, window, arm, edits)
    prep_ms = 1.e3*(stamp()-start)
    if identity is not None:
        np.savez(folder/f"{name}_ids.npz", **identity)
    elapsed = 0.
    cost = []
    gradients, touched = set(), set()
    for step, indices in enumerate(batches, 1):
        begin = stamp()
        loss = opt.step(window.sample(indices))
        step_ms = 1.e3*(stamp()-begin)
        elapsed += step_ms
        touched.update(indices)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name} nonfinite at step {step}")
        if step == 1:
            for key, value in opt.p.items():
                if value.requires_grad:
                    if value.grad is None or not torch.isfinite(value.grad).all():
                        raise FloatingPointError(f"{key} has invalid gradient")
                    if value.grad.abs().max() > 0:
                        gradients.add(key)
        row = dict(arm=name, step=step, selected=" ".join(str(window.uid[i]) for i in indices),
                   seen_views=len(touched), sample_loss=float(loss), init_ms=prep_ms, step_ms=step_ms,
                   solver_ms=prep_ms+elapsed, materialize_ms="", delivery_ms="", peak_alloc_bytes="",
                   input_sha=prefix, output_sha="", gradients=" ".join(sorted(gradients)), **info)
        if step in steps:
            begin = stamp()
            out = snapshot(model, opt.p, counts, fixed_rotation=arm < 3)
            ms = 1.e3*(stamp()-begin)
            row.update(materialize_ms=ms, delivery_ms=ms+prep_ms+elapsed,
                       peak_alloc_bytes=torch.cuda.max_memory_allocated(), output_sha=out.fingerprint)
            checkpoint(folder/f"{name}_k{step}.npz", out)
            print(name, step, len(out.counts), round(row["delivery_ms"], 2), flush=True)
        cost.append(row)
    save(folder/f"{name}_steps.csv", cost)


def anchored(root, packets, source, folder):
    """Use the C6 map with the actual committed, revised historical poses."""
    base = SeedMap.load(source/"map.npz")
    frames = []
    with np.load(source/"anchors.npz", allow_pickle=False) as data:
        for i, ts, pose in zip(data["anchor"], data["stamps"], data["T_wc"], strict=True):
            if i < 0 or i % 8 or (i+1) % 40 == 0 or packets[i][0] != ts:
                raise ValueError("anchor/packet mismatch")
            frames.append(observation(root, packets[i], pose))
    if len(frames) != base.frames or frames[-1].time != base.last_time:
        raise ValueError("map/anchor mismatch")
    checkpoint(folder/"D0_k0.npz", base)
    return base, frames


def solve(root, packets, track, folder, variants, steps, anchors=None):
    # Replay all scheduled RGB-D writes and verify the exact prefix fingerprint
    # before reusing a previously materialized result.
    base, frames = (anchored(root, packets, anchors, folder) if anchors else
                    seed(root, packets, track, folder))
    window = Keyframes.from_frames(frames)
    batches = schedule(frames, max(steps))
    warm = WindowAdam(parameters(base), 4)
    for sample in batches[:2]:
        warm.step(window.sample(sample))
    del warm
    for name, arm, edits in variants:
        done = folder/f"{name}_steps.csv"
        if done.exists():
            rows = read(done)
            available = {int(r["step"]): r for r in rows if r["output_sha"]}
            if rows[0]["input_sha"] != base.fingerprint:
                raise ValueError("stale input in resume directory")
            for step in steps:
                model = SeedMap.load(folder/f"{name}_k{step}.npz")
                if model.fingerprint != available[step]["output_sha"]:
                    raise ValueError("changed output in resume directory")
            continue
        # Preserve incomplete snapshots before restarting a failed arm.
        for path in folder.glob(f"{name}_k*.npz"):
            path.rename(path.with_suffix(f".partial{path.stat().st_mtime_ns}"))
        refit(base, window, batches, arm, steps, folder, name, edits)


def evaluate(root, packets, folder, names, stem, device):
    engine = Tiled(device)
    # Keep snapshots local. Query RGB-D remains inaccessible to the solver.
    def sequence():
        maps = {name: arrays(SeedMap.load(folder/f"{name}.npz")) for name in names}
        for i, query in queries(root, packets):
            yield i, query, maps
    score_series(engine, sequence(), folder, stem)


def parse_variant(name):
    if name in ("D6nobirth", "D6nosplit", "D6noprune", "D6nomerge"):
        return name, 6, name[2:]
    if name not in [f"D{i}" for i in range(1, 8)]:
        raise ValueError(f"unknown arm {name}")
    return name, int(name[1:]), "all"


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--track", type=Path)
    source.add_argument("--anchors", type=Path, help="folder with C6 map and anchors")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=[f"D{i}" for i in range(1, 8)])
    p.add_argument("--steps", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--score", choices=["only", "after", "off"], default="after")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--stem", default="fit")
    a = p.parse_args()
    variants = [parse_variant(v) for v in a.arms]
    if min(a.steps) < 1:
        p.error("steps must be positive")
    setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    packets, _ = pairs(a.root)
    if a.score != "only":
        solve(a.root, packets, a.track, a.folder, variants, a.steps, a.anchors)
        gc.collect()
        torch.cuda.empty_cache()
    if a.score != "off":
        names = ["D0_k0"]+[f"{name}_k{k}" for name in a.arms for k in a.steps]
        evaluate(a.root, packets, a.folder, names, a.stem, a.device)
