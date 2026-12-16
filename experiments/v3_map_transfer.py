"""D4 and D5 on training-space trajectories, kept out of held-space claims.

Use the first shared non-query reference after trajectory sealing. The
unmasked sensor-only solve never uses motion capture. --mask is an offline
input-availability diagnostic and is not eligible as autonomous evidence.
"""
from argparse import ArgumentParser
from pathlib import Path

import torch

from experiments.v3_bench import reference_transform
from experiments.v3_map_fit import refit
from experiments.v3_map_seed import (
    Tiled, SeedMap, arrays, checkpoint, inputs, low, observation, pairs, poses,
    read, role, save, score_series, setup, verify_track,
)
from splatgain.v3_map import Keyframes, schedule


def frames(root, packets, track):
    if track:
        yield from inputs(root, packets, track)
        return
    truth = poses(root, [t for t, _, _ in packets])
    _, to_map = reference_transform(packets, truth, None)
    for i in range(0, len(packets), 8):
        if role(i, 40) != "sensor":
            raise ValueError("holdout leaked")
        t = packets[i][0]
        yield i, observation(root, packets[i], to_map @ truth[t]) if t in truth else None


def valid_clock(records, size):
    if [int(r["index"]) for r in records] != list(range(0, size, 8)):
        raise ValueError("expected all original scheduled write indices")
    if any(r["integrated"] not in ("0", "1") for r in records):
        raise ValueError("invalid availability mask")
    return {int(r["index"]) for r in records if r["integrated"] == "1"}


def locked_batches(records, ids):
    lookup = {int(i): j for j, i in enumerate(ids)}
    if len(lookup) != len(ids) or [int(r["step"]) for r in records] != list(range(1, 33)):
        raise ValueError("bad fixed 32-step schedule")
    out = []
    for r in records:
        selected = [int(k) for k in r["selected"].split()]
        if len(set(selected)) != 3 or len(selected) != 3 or any(i not in lookup for i in selected):
            raise ValueError("invalid or unavailable fitting frame")
        out.append([lookup[i] for i in selected])
    return out


def solve(root, packets, track, folder, check, mask=None, fixed=None):
    model = SeedMap(max_additions=3072)
    views, writes = [], []
    allowed = valid_clock(read(mask), len(packets)) if mask else None
    for i, f in frames(root, packets, track):
        if allowed is not None and i not in allowed:
            f = None
        if f is not None:
            model.update(low(f, f.pose))
            views.append(f)
        writes.append(dict(index=i, integrated=int(f is not None), points=len(model.counts)))
    if allowed is not None and {int(f.uid) for f in views} != allowed:
        raise ValueError("a requested common observation is unavailable")
    if check and SeedMap.load(check).fingerprint != model.fingerprint:
        raise ValueError("existing benchmark map mismatch")
    checkpoint(folder/"D0_k0.npz", model)
    save(folder/"frames.csv", writes)
    print("prefix", model.fingerprint, model.frames, len(model.counts), flush=True)
    window = Keyframes.from_frames(views)
    batches = locked_batches(read(fixed), window.uid) if fixed else schedule(views, 32)
    for arm in (4, 5):
        name = f"D{arm}"
        done = folder/f"{name}_steps.csv"
        target = folder/f"{name}_k32.npz"
        if done.exists():
            row = read(done)[-1]
            if locked_batches(read(done), window.uid) != batches:
                raise ValueError("stale camera schedule")
            if row["input_sha"] != model.fingerprint or row["output_sha"] != SeedMap.load(target).fingerprint:
                raise ValueError("changed map in restart directory")
            continue
        if target.exists():
            target.rename(target.with_suffix(f".partial{target.stat().st_mtime_ns}"))
        refit(model, window, batches, arm, [32], folder, name)


def score(root, packets, track, folder, device):
    truth = poses(root, [t for t, _, _ in packets])
    predicted = verify_track(packets, read(track)) if track else None
    anchor, to_map = reference_transform(packets, truth, predicted)
    save(folder/"anchor.csv", [dict(index=anchor, supplied=int(track is None), pairs=len(packets))])
    maps = {n: arrays(SeedMap.load(folder/f"{n}.npz")) for n in ("D0_k0", "D4_k32", "D5_k32")}
    def series():
        for i, pack in enumerate(packets):
            if role(i, 40) == "query":
                t = pack[0]
                pose = to_map @ truth[t] if t in truth else None
                yield i, observation(root, pack, pose), maps
    score_series(Tiled(device), series(), folder, "joint")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--track", type=Path)
    p.add_argument("--mask", type=Path, help="offline 0/1 availability ledger of scheduled writes")
    p.add_argument("--fixed-schedule", type=Path, help="offline step ledger for paired observations")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--check", type=Path, help="verify D0 against a previously sealed benchmark map")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--gpu-fraction", type=float, default=1., help="PyTorch allocation cap as a fraction of device memory")
    args = p.parse_args()
    if not 0 < args.gpu_fraction <= 1:
        p.error("invalid allocation cap")
    setup()
    args.folder.mkdir(parents=True, exist_ok=True)
    # A single map worker should not monopolize a shared GPU.
    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    packets, _ = pairs(args.root)
    solve(args.root, packets, args.track, args.folder, args.check, args.mask, args.fixed_schedule)
    torch.cuda.empty_cache()
    score(args.root, packets, args.track, args.folder, args.device)
