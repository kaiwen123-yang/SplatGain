"""Live CPU publication check with fixed S6 networks and deferred query scoring."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from splatgain.publish import Publisher, expiring_preview
from splatgain.real.sequence import digest

ARMS = {"local_middle2": ("base", "attention", "normal"),
        "fixed_middle2": ("fixed", "attention", "normal"),
        "fixed_mlp_middle2": ("fixed", "mlp", "normal")}


def receive(channel, frame, refined):
    version = channel.read(frame, refined=refined, timeout=10.)
    return version, perf_counter_ns()


def live(items, networks, probe, arm, control, reader):
    import cv2
    from splatgain.stream import RGBDStream
    from splatgain.online import StreamPolicy
    cv2.setRNGSeed(2407)
    stream = RGBDStream(stride=4, max_additions=3072)
    engine = StreamPolicy(networks, probe, 11, ARMS[arm], "middle2")
    channel = Publisher()
    records, checks, older = [], [], None
    for frame, item in enumerate(items, 1):
        job = reader.submit(receive, channel, frame, False)
        start = perf_counter_ns()
        row = stream.push(item)
        if not row["committed"]:
            raise ValueError("tracking failure")
        T = np.asarray(row["pose"])
        mapper = stream.mapper
        fused = perf_counter_ns()
        fields, retired = expiring_preview(mapper, engine)
        base = channel.publish(frame, item.time, fields)
        seen, acknowledged = job.result()
        if seen is not base or acknowledged < base.published_ns:
            raise ValueError("unavailable fused version")
        if older and (channel.read(older.frame) is not None or channel.refine(older, fields) is not None):
            raise ValueError("stale version still usable")
        older = base
        raw = {k: v.numpy() for k, v in vars(mapper.field).items()}
        checks.append(digest(T, raw["ids"], raw["center"], raw["rgb"]))
        changed = np.flatnonzero((raw["log_scale"] != base.field["log_scale"]).any(1))
        if len(changed) != retired:
            raise ValueError("expiry count mismatch")
        if frame % 3:
            if retired or engine.update(mapper, item, T) is not None:
                raise ValueError("unexpected intermediate edit")
            continue
        if channel.read(frame, refined=True) is not None:
            raise ValueError("future edit visible")
        job = reader.submit(receive, channel, frame, True)
        before = perf_counter_ns()
        event = engine.update(mapper, item, T)
        ready = perf_counter_ns()
        current = channel.refine(base, {k: v.numpy() for k, v in vars(mapper.field).items()})
        final, received = job.result()
        if (current is None or final is not current or received < current.published_ns
                or current.published_ns <= base.published_ns):
            raise ValueError("unavailable refined version")
        if (retired != event["retired"] or not np.array_equal(
                base.field["log_scale"][changed], final.field["log_scale"][changed])):
            raise ValueError("expired scales exposed")
        del event["timing"]
        reference = control["events"][frame//3-1]
        if dict(state=mapper.fingerprint, **event) != reference:
            raise ValueError("actual edits differ from S6")
        fields = mapper._state()
        if digest(*(final.field.get(k, v) for k, v in fields.items())) != reference["state"]:
            raise ValueError("published map differs from committed map")
        timings = dict(push=fused-start, preview=base.published_ns-fused,
                       read_preview=acknowledged-base.published_ns, decision=ready-before,
                       refine=current.published_ns-ready, read_refined=received-current.published_ns,
                       gap=current.published_ns-base.published_ns)
        records.append((raw, seen, final, retired, timings))
    if digest(np.asarray(checks, dtype="S64")) != control["centres"]:
        raise ValueError("trajectory drift")
    return records


def score(query, pose, field, backend):
    from splatgain.decision import _states, CORRECT
    mask = query.depth > 0
    z = backend(field, query.K, pose, query.size)[0][..., 5][mask]
    if not np.isfinite(z).all() or (z < 0).any():
        raise ValueError("invalid depth")
    ref = query.depth[mask].astype(float)
    return [int((_states(np.where(z > 0, z, np.inf), ref, t) == CORRECT).sum()) for t in (.10, .05)]


def run(work, name, reader, probe, backend):
    from experiments.s4_deadline import frames
    from experiments.s6_decisions import load
    seq, items, origin, factor = frames(name, work)
    args = Namespace(local=work/"s5/local01", upper=work/"s5/gate01", gate=work/"s6/gate01",
                     value=work/"s6/value01", experts=work/"s6/experts01")
    networks = load(args, name, 11)
    receipt = json.loads((ROOT/f"results/s6/follow11/{name}.json").read_bytes())
    if receipt["manifest"] != seq.sha:
        raise ValueError("input mismatch")
    controls = {k: receipt["arms"][k+"_11"] for k in ARMS}
    paths = {k: live(items, networks, probe, k, controls[k], reader) for k in ARMS}
    cache = {}
    for i, q in enumerate(seq.scoring()):
        if sum(f.time < q.time for f in items) != 3*i+3:
            raise ValueError("query chronology mismatch")
        pose = np.linalg.inv(origin) @ q.pose
        pose[:3, 3] *= factor
        for arm, records in paths.items():
            raw, preview, final, retired, timings = records[i]
            row = dict(room=name, arm=arm, seed=11, frame=preview.frame, query=q.uid,
                       valid=int((q.depth > 0).sum()), retired=retired)
            for stage, field in (("raw", raw), ("preview", preview.field), ("final", final.field)):
                token = (i, digest(*(field[k] for k in sorted(field))))
                if token not in cache:
                    cache[token] = score(q, pose, field, backend)
                row[stage+"10"], row[stage+"5"] = cache[token]
            if [row["final10"], row["final5"]] != controls[arm]["arrival"]["per_view"][i][1:3]:
                raise ValueError("render mismatch")
            row.update({k+"_ms": round(v/1e6, 5) for k, v in timings.items()})
            yield row


def main():
    import torch
    import cv2
    from splatgain.multiview import Probe
    from splatgain.tiled import Tiled
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT/"work")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("fresh output required")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    backend = Tiled("cpu", build_dir=args.work/"s7/delivery")
    probe = Probe(folder=args.work/"s7/delivery")
    rows = []
    with ThreadPoolExecutor(max_workers=1) as reader:
        for name in ("vista_new", "bonn", "vista_b3"):
            rows.extend(run(args.work, name, reader, probe, backend))
            print(name, "cumulative reads", len(rows), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
