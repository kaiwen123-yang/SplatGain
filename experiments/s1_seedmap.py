"""Given-pose RGB-D accumulation at stride 16. Score only the matching map prefix."""
import argparse
from copy import copy
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from splatgain.real.metrics import aggregate_views, evaluate_view
from splatgain.real.sequence import Sequence
from splatgain.seedmap import SeedMap

MODES = ("anisotropic", "radius", "volume", "birth_only")


def elapsed(start):
    return (perf_counter_ns()-start)*1.e-6


def timings(samples):
    return dict(n=len(samples), total_ms=sum(samples), first_ms=samples[0],
                median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))


def build(frames, folder):
    """No query data is loaded during mapping. Retain three-frame prefix states."""
    mapper = SeedMap()
    events, states = [], []
    birth_center, birth_rgb = [], []
    split = len(frames)//2
    checkpoint = Path(folder)/"midpoint.npz"
    for i, frame in enumerate(frames, 1):
        start = perf_counter_ns()
        event = mapper.update(frame)
        event.update(update_ms=elapsed(start), input_hash=frame.fingerprint, state=mapper.fingerprint)
        events.append(event)
        if event["added"]:
            birth_center.append(mapper.field.center[-event["added"]:])
            birth_rgb.append(mapper.field.rgb[-event["added"]:])
        if i % 3 == 0:
            # update() always allocates a new field and new counts.
            frozen = copy(mapper)
            frozen.field = replace(frozen.field, center=torch.cat(birth_center), rgb=torch.cat(birth_rgb))
            states.append((copy(mapper), frozen))
        if i == split:
            start = perf_counter_ns()
            mapper.save(checkpoint)
            save_ms = elapsed(start)
    start = perf_counter_ns()
    resumed = SeedMap.load(checkpoint)
    load_ms = elapsed(start)
    if resumed.fingerprint != events[split-1]["state"]:
        raise AssertionError("midpoint state changed")
    start = perf_counter_ns()
    for event, frame in zip(events[split:], frames[split:], strict=True):
        resumed.update(frame)
        if resumed.fingerprint != event["state"]:
            raise AssertionError("continuation diverged")
    replay = dict(at=split, bytes=checkpoint.stat().st_size, save_ms=save_ms, load_ms=load_ms,
                  replay_ms=elapsed(start), matched_suffix_states=len(frames)-split,
                  final=resumed.fingerprint)
    return states, events, replay


def score(mapper, births, query, index):
    if not mapper.last_time < query.time:
        raise ValueError("query must follow the frozen map")
    images, depths, times = {}, {}, {}
    pos = index % len(MODES)
    for mode in MODES[pos:]+MODES[:pos]:
        source = births if mode == "birth_only" else mapper
        start = perf_counter_ns()
        image = source.render(query, isotropic=mode in ("radius", "volume"), equal_volume=mode=="volume")
        times[mode] = elapsed(start)
        images[mode] = image.rgb.numpy()
        depth = image.surface_depth.numpy()
        depths[mode] = np.where(depth > 0, depth, np.inf)
    pairs = {}
    for cm in (10, 5):
        for mode in MODES[1:]:
            pairs[f"{mode}_{cm}cm"] = evaluate_view(
                depths[mode], depths["anisotropic"], query.depth,
                images[mode], images["anisotropic"], query.rgb, query.mask, tol=cm/100, ring_px=1)
    record = dict(uid=query.uid, input_hash=query.fingerprint, after=mapper.frames,
                  points=len(mapper.counts), render_ms=times,
                  transitions={k:v["regions"]["full"]["transitions"] for k, v in pairs.items()})
    return record, pairs


def scene(root, name):
    seq = Sequence(root/name/"sequence.json", stride=16)
    with gzip.open(ROOT/f"results/real_v1/{name}_report.json.gz", "rt", encoding="utf8") as stream:
        frozen = json.load(stream)
    if (seq.sha != frozen["sequence_sha256"] or len(seq.maps) != 3*len(seq.queries)
            or [r["id"] for r in seq.queries] != frozen["query_ids"]
            or [r["id"] for r in seq.maps] != [v["frame_id"] for v in frozen["events"]]):
        raise ValueError("manifest or split changed")
    start = perf_counter_ns()
    maps = seq.mapping()
    map_io_ms = elapsed(start)
    with TemporaryDirectory() as folder:
        states, events, replay = build(maps, folder)
    start = perf_counter_ns()
    queries = seq.scoring()
    query_io_ms = elapsed(start)
    views, reports = [], []
    for i, ((mapper, births), query) in enumerate(zip(states, queries, strict=True)):
        if mapper.fingerprint != events[3*i+2]["state"]:
            raise AssertionError("frozen prefix changed")
        if i+1 < len(queries) and not query.time < maps[3*i+3].time:
            raise ValueError("query outside chronological gap")
        view, pairs = score(mapper, births, query, i)
        views.append(view)
        reports.append(pairs)
    pooled = {k:aggregate_views(r[k] for r in reports) for k in reports[0]}
    timing = dict(mapping=timings([e["update_ms"] for e in events]),
                  render={k:timings([v["render_ms"][k] for v in views]) for k in MODES},
                  map_io_ms=map_io_ms, query_io_ms=query_io_ms)
    return dict(sequence_sha256=seq.sha, reference=seq.info["reference_kind"], size_hw=maps[0].size,
                events=events, views=views, checkpoint=replay, pooled=pooled, timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("work/real"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh path")
    torch.set_num_threads(1)
    result = dict(scope="Known poses, small real development sequences, CPU single pass, no training",
                  torch=str(torch.__version__), numpy=str(np.__version__), threads=torch.get_num_threads(),
                  grid="stride=16, raw index=7+16*i on both axes. 3 map frames then 1 query.",
                  comparisons="rows: control, columns: anisotropic. Prefix states, same birth decisions.",
                  scenes={name:scene(args.root, name) for name in ("bonn", "vista")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for name, data in result["scenes"].items():
        print(name, data["timing"])
        for key, pair in data["pooled"].items():
            r = pair["regions"]["full"]
            print(key, r["old"]["correct_rate"], r["new"]["correct_rate"], r["net_count"])


if __name__ == "__main__":
    main()
