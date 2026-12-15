"""Reversible footprint tests on frozen causal SeedMap prefixes, without replanning."""
import argparse
from copy import copy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.real.metrics import aggregate_views, evaluate_view
from splatgain.real.sequence import Sequence, digest
from splatgain.seedmap import SeedMap

CLIPS = {"bonn":"real/bonn", "desk":"real/vista", "hall":"b2/extra/vista_new",
         "kitchen":"b3/extra/vista_b3"}
SEEDS = (4103, 4109, 4111)
SHRINK = .8


def birth_flags(frame, newborn):
    """Project only newly born centres back to their source pixels. Never use query images."""
    h, w = frame.size
    p = (newborn-frame.pose[:3, 3]) @ frame.pose[:3, :3]
    uvz = p @ frame.K.T
    x,y = np.rint(uvz[:, :2]/uvz[:, 2:]).astype(int).T
    if not ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all():
        raise ValueError("birth outside image")
    depth = frame.depth.astype(float)
    np.testing.assert_allclose(p[:, 2], depth[y, x], atol=2.e-6, rtol=0)
    valid = np.isfinite(depth) & (depth >= .12) & (depth <= 8.)
    padded = np.pad(np.where(valid, depth, -np.inf), 1, constant_values=-np.inf)
    far = np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).max(axis=(-2, -1))
    return far[y, x] > depth[y, x]+.10


def masks_for_birth(frame, newborn, generators):
    flags = birth_flags(frame, newborn)
    return {"all":np.ones(len(flags), dtype=bool), "edge":flags,
            **{name:rng.permutation(flags) for name,rng in generators.items()}}


def resized(mapper, mask):
    if mask.dtype != np.bool_ or mask.shape != (len(mapper.counts),):
        raise ValueError("expected one flag per frozen id")
    trial = copy(mapper)
    logs = trial.field.log_scale.clone()
    logs[torch.from_numpy(mask), :2] += np.log(SHRINK)
    trial.field = replace(trial.field, log_scale=logs)
    return trial


def poses(frames, base, factor):
    result = []
    for f in frames:
        pose = base @ f.pose
        pose[:3, 3] *= factor
        result.append(replace(f, pose=pose))
    return result


def build(frames):
    generators = {f"random_{seed}":np.random.default_rng(seed) for seed in SEEDS}
    masks = {k:[] for k in ("all", "edge", *generators)}
    mapper, states, events = SeedMap(), [], []
    for i, f in enumerate(frames, 1):
        event = mapper.update(f)
        born = mapper.field.center[len(mapper.counts)-event["added"]:].numpy()
        flags = masks_for_birth(f, born, generators)
        for k, v in flags.items():
            masks[k].append(v)
        events.append(dict(uid=f.uid, added=event["added"], edge=int(flags["edge"].sum()),
                           labels={k:digest(v) for k,v in flags.items()}))
        if i % 3 == 0:
            states.append((copy(mapper), {k:np.concatenate(v) for k,v in masks.items()}))
    return states, events


def readout(mapper, masks, query):
    def channels(m, **kwargs):
        image = m.render(query, **kwargs)
        depth = image.surface_depth.numpy()
        return np.where(depth>0, depth, np.inf), image.rgb.numpy()
    if mapper.last_time >= query.time:
        raise ValueError("invalid predictive prefix")
    source = mapper.fingerprint
    ref, color = channels(mapper)
    methods = {k:channels(resized(mapper, m)) for k,m in masks.items()}
    methods["radius"] = channels(mapper, isotropic=True)
    methods["volume"] = channels(mapper, isotropic=True, equal_volume=True)
    if mapper.fingerprint != source:
        raise AssertionError("irreversible readout")
    return {str(cm):{k:evaluate_view(ref, depth, query.depth, color, rgb, query.rgb, query.mask,
                                      tol=cm/100, ring_px=1) for k,(depth,rgb) in methods.items()}
            for cm in (10,5)}


def compact(report):
    return {region:dict(transitions=r["transitions"], n=r["valid_depth"],
                        gain=r["gain_count"], harm=r["harm_count"], net=r["net_count"],
                        psnr_db=[r["old"]["psnr_db"],r["new"]["psnr_db"]],
                        ssim=[r["old"]["ssim"],r["new"]["ssim"]])
            for region,r in report["regions"].items() if r["valid_depth"]}


def run_clip(root, name, control, scaled):
    seq = Sequence(root/CLIPS[name]/"sequence.json", 16)
    if seq.sha != control["sequence"]:
        raise ValueError("different input sequence")
    factor = 1. if name=="bonn" else .256
    raw = seq.mapping()
    base = np.linalg.inv(raw[0].pose)
    frames = poses(raw, base, factor)
    frames[0] = replace(frames[0], pose=np.eye(4))
    states, events = build(frames)
    hashes = [m.fingerprint for m,_ in states]
    expected = control["map_hashes"]["given"] if name=="bonn" else scaled["given_hashes"]
    if hashes != expected:
        raise AssertionError("SeedMap state differs from reference")
    queries = poses(seq.scoring(), base, factor)
    records, reports = [], []
    reference = control if name=="bonn" else scaled
    for i, ((mapper, masks), query) in enumerate(zip(states, queries, strict=True)):
        report = readout(mapper, masks, query)
        reports.append(report)
        old = reference["queries"][i]
        if old["uid"]!=query.uid:
            raise ValueError("changed query order")
        for cm, methods in report.items():
            baseline = np.sum(old["depths"]["given_origin"][cm], 0)
            for row in methods.values():
                np.testing.assert_array_equal(np.sum(row["regions"]["full"]["transitions"],1), baseline)
        records.append(dict(uid=query.uid, query=query.fingerprint, after=mapper.frames, points=len(mapper.counts),
                            edge=int(masks["edge"].sum()), state=hashes[i],
                            transitions={cm:{k:v["regions"]["full"]["transitions"] for k,v in methods.items()}
                                         for cm,methods in report.items()}))
    totals = {cm:{name:compact(aggregate_views(r[cm][name] for r in reports)) for name in methods}
              for cm,methods in reports[0].items()}
    print(name, records[-1]["points"], records[-1]["edge"],
          {k:v["full"]["net"] for k,v in totals["10"].items()}, flush=True)
    return dict(manifest=seq.sha, scale=factor, births=events, views=records, pooled=totals)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT/"work")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a fresh path")
    torch.set_num_threads(1)
    def load(name):
        return json.loads((ROOT/f"results/s1/{name}.json").read_text(encoding="utf8"))["clips"]
    control, scaled = load("tracking"), load("tracking_scale")
    result = dict(scope="Post-hoc footprint readout at 40x30, identities and updates fixed, no policy rerun",
                  torch=str(torch.__version__), numpy=str(np.__version__), seeds=SEEDS, shrink=SHRINK,
                  labels="3x3 with a valid neighbor more than 10cm deeper, frozen at birth",
                  comparison="rows default, columns intervention, order near/correct/far/miss",
                  clips={k:run_clip(args.root, k, control[k], scaled[k]) for k in CLIPS})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",",":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
