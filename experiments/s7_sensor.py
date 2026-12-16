"""CPU verification of frozen S6 edits and removal of Bonn pose-aided depth alignment."""
import argparse
import csv
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from splatgain.real.sequence import Frame, digest
from splatgain.tiled import Tiled
from splatgain.birth import apply, assignment, regions
from splatgain.footprint import radius
from splatgain.geometry import so3_exp, so3_log
from splatgain.real import bonn
from splatgain.real.metrics import _edges

S6 = ROOT / "results/s6"
DEV = ("bonn", "vista", "vista_new", "vista_b3", "meeting")
SEEDS = (11, 29, 47)
KEYS = ("ids", "center", "orientation", "log_scale", "opacity_logit", "rgb")


def motion(history, rgb_time, dt):
    """Approximate T_rgb^-1 T_depth by scaling the last accepted relative motion."""
    if history and history[-1][0] >= rgb_time:
        raise ValueError("future or current pose")
    step = np.eye(4)
    if len(history) >= 2:
        (t0, a), (t1, b) = history[-2:]
        if t0 >= t1:
            raise ValueError("invalid pose order")
        rel = np.linalg.solve(a, b)
        fraction = dt / (t1 - t0)
        step[:3, :3] = so3_exp(so3_log(rel[:3, :3]) * fraction)
        step[:3, 3] = rel[:3, 3] * fraction
    return step


def bonn_pairs(seq, records):
    import cv2
    root = seq.root / "static_close_far"
    times, paths = bonn._images(root, "depth")
    seen = set()
    for rec in records:
        t = rec["timestamp"]
        i = int(np.argmin(abs(times - t)))
        if (i in seen or abs(times[i] - t) > .02 or
                times[i] != rec.get("depth_timestamp", times[i])):
            raise ValueError("different depth pairing")
        seen.add(i)
        image = cv2.imread(str(root / paths[i]), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint16 or image.shape != (480, 640):
            raise ValueError("invalid depth")
        yield rec["id"], times[i] - t, image


def bonn_replay(seq, items):
    """Same static calibration and image packets. No motion-capture pose in either new arm."""
    import cv2
    from splatgain.stream import RGBDStream
    rays = bonn._depth_rays()
    samples = list(bonn_pairs(seq, seq.maps))
    results = {}
    for mode in ("archive", "identity", "previous"):
        cv2.setRNGSeed(2407)
        system = RGBDStream(stride=4, max_additions=3072)
        history, snapshots, trace = [], [], []
        for i, (f, (uid, dt, codes)) in enumerate(zip(items, samples, strict=True)):
            if uid != f.uid:
                raise ValueError("packet mismatch")
            if mode != "archive":
                step = motion(history, f.time, dt) if mode == "previous" else np.eye(4)
                z = bonn.align_depth(codes, rays, step, np.eye(4))
                z = np.rint(1000 * np.where((z >= .12) & (z <= 8), z, 0.)) / 1000.
                f = replace(f, depth=z)
            row = system.push(f)
            if row["committed"]:
                history.append((f.time, np.asarray(row["pose"])))
            trace.append((uid, dt, (f.depth > 0).sum(), row["pose"]))
            if i % 3 == 2:
                snapshots.append({k: v.numpy() for k, v in vars(system.mapper.field).items()})
        results[mode] = (snapshots, trace)
    return results


def frozen(items, logs, keys=None):
    """Resolve committed commands and expiries without fitting or loading a network."""
    import cv2
    from splatgain.stream import RGBDStream
    from splatgain.duration import advance, remember
    cv2.setRNGSeed(2407)
    system = RGBDStream(stride=4, max_additions=3072)
    if keys is None:
        keys = ("keep", *(f"fixed_middle2_{s}" for s in SEEDS))
    if "keep" not in keys or any(k != "keep" and "_middle2_" not in k for k in keys):
        raise ValueError("expected keep and fixed two-batch arms")
    states = {k: [] for k in keys}
    active = {k: [] for k in states}
    start = 0
    for t, f in enumerate(items):
        row = system.push(f)
        if not row["committed"]:
            raise ValueError("archived tracking failure")
        if t % 3 != 2:
            continue
        j = t // 3
        T = np.asarray(row["pose"])
        base = system.mapper._state()
        K = f.K.copy()
        K[:2, 2] -= 1
        K[:2] /= 4
        view = Frame(f.uid, f.time, K, T, f.rgb[1::4, 1::4], f.depth[1::4, 1::4])
        group = regions(base, start, view)
        r = radius(base, group)
        for k, series in states.items():
            event = logs[k]["events"][j]
            state = dict(base)
            if k != "keep":
                if event["cohort"] != digest(group):
                    raise ValueError("different candidates")
                if j:
                    for key in ("log_scale", "orientation", "opacity_logit"):
                        state[key] = np.concatenate((series[-1][key], base[key][start:]))
                state, active[k], retired, _ = advance(active[k], j, state, base["counts"],
                                                        view, "middle2")
                if retired != event["retired"]:
                    raise ValueError("expiry drift")
                code = assignment(group, np.array(list(map(int, event["actions"]))))
                old = remember(j, state, group, base["counts"], code, r)
                if old is not None:
                    active[k].append(old)
                state = apply(state, code, T[:3, :3])
            if digest(*state.values()) != event["state"]:
                raise ValueError(f"map drift {k} {j}")
            series.append({key: state[key] for key in KEYS})
        start = len(group)
    return states


def render(backend, field, q, pose, expected=None):
    img = backend(field, q.K, pose, q.size)[0]
    z = np.where(img[..., 5] > 0, img[..., 5], np.inf)
    valid = q.depth > 0
    gap = np.abs(z - q.depth)
    hits = [int((valid & (gap <= tol)).sum()) for tol in (.10, .05)]
    if expected is not None and [q.uid, *hits, len(field["ids"])] != expected:
        raise ValueError(f"unmatched S6 view {q.uid}")
    return z, hits, np.square(img[..., :3] - q.rgb).mean()


def delta(z0, z1, depth):
    return (abs(z1 - depth) <= .1).astype(np.int8) - (abs(z0 - depth) <= .1)


def counts(a, b, zone):
    """3 by 3 table. Rows = reference changes, columns = sensor changes."""
    return np.bincount((3 * (a[zone] + 1) + b[zone] + 1), minlength=9)


def unpack(row):
    r = row.reshape(3, 3)
    return dict(rays=r.sum(), ref=r[2].sum() - r[0].sum(), sensor=r[:, 2].sum() - r[:, 0].sum(),
                both_harm=r[0, 0], ref_harm_only=r[0, 1], ref_harm_sensor_gain=r[0, 2],
                sensor_harm_only=r[1, 0], sensor_gain_only=r[1, 2], ref_gain_sensor_harm=r[2, 0],
                ref_gain_only=r[2, 1], both_gain=r[2, 2])


def split(ref, raw):
    good = ref > 0
    common = good & (raw >= .12) & (raw <= 8)
    # Original edge flag, plus a fixed two-pixel margin for misregistration.
    band = np.pad(_edges(ref, good, .1), 2, constant_values=False)
    edge = np.lib.stride_tricks.sliding_window_view(band, (5, 5)).any(axis=(-1, -2))
    gap = raw.astype(float) - ref
    bands = {"le5": abs(gap) <= .05, "5to10": (abs(gap) > .05) & (abs(gap) <= .10),
             "near10": gap < -.10, "far10": gap > .10}
    zones = {f"{name}_{band}": common & focus & flag
             for name, focus in (("edge", edge), ("other", ~edge)) for band, flag in bands.items()}
    return common, zones


def shifts(raw):
    """Common valid support of center and four neighbors. Exclude wrapped borders."""
    alternatives = {"center": raw}
    for name, axis, step in (("x+", 1, 1), ("x-", 1, -1), ("y+", 0, 1), ("y-", 0, -1)):
        alternatives[name] = np.roll(raw, -step, axis=axis)
    ok = np.ones_like(raw, dtype=bool)
    for depth in alternatives.values():
        ok &= (depth >= .12) & (depth <= 8)
    ok[[0, -1], :] = False
    ok[:, [0, -1]] = False
    return ok, alternatives


def compare(n, seq, states, logs, origin, factor, backend, tables):
    from experiments.s3_trace import sensor
    audit = None
    if n != "meeting":
        audit = json.loads((S6 / "paired2" / f"{n}.json").read_bytes())["arms"]
        observed = dict(sensor(n, seq))
    extra = {}
    if n == "bonn":
        rays = bonn._depth_rays()
        extra = {uid: bonn.align_depth(img, rays, np.eye(4), np.eye(4))
                 for uid, dt, img in bonn_pairs(seq, seq.queries)}
    by_zone = defaultdict(lambda: np.zeros(9, dtype=np.int64))
    for i, q in enumerate(seq.scoring()):
        pose = np.linalg.inv(origin) @ q.pose
        pose[:3, 3] *= factor
        good = q.depth > 0
        if audit is not None:
            raw = observed[q.uid]
            common, zones = split(q.depth, raw)
            interior, variants = shifts(raw)
            offsets = {f"shift_{label}": (good & interior, image) for label, image in variants.items()}
            if n == "bonn":
                other = extra[q.uid]
                same = common & (other >= .12) & (other <= 8)
                offsets.update(time_archive=(same, raw), time_identity=(same, other))
        for clock, j in (("arrival", i), ("final", -1)):
            for name, series in states.items():
                z, hits, _ = render(backend, series[j], q, pose, logs[name][clock]["per_view"][i])
                if name == "keep":
                    before, keep = z, hits
                    continue
                seed = int(name.split("_")[-1])
                a = delta(before, z, q.depth)
                record = dict(room=n, clock=clock, seed=seed, query=q.uid, valid=good.sum(),
                              net10=hits[0]-keep[0], net5=hits[1]-keep[1])
                if audit is not None:
                    b = delta(before, z, raw)
                    pair = counts(a, b, common)
                    record.update(no_sensor_rays=(good & ~common).sum(),
                                  no_sensor_net=a[good & ~common].sum(), **unpack(pair))
                    by_zone[clock, seed, "common"] += pair
                    for label, zone in zones.items():
                        by_zone[clock, seed, label] += counts(a, b, zone)
                    for label, (zone, image) in offsets.items():
                        by_zone[clock, seed, label] += counts(a, delta(before, z, image), zone)
                tables["sensor_views"].append(record)
    for (clock, seed, label), row in by_zone.items():
        totals = unpack(row)
        if label == "common":
            old = audit[f"fixed_middle2_{seed}"][clock][0]
            if [totals[k] for k in ("rays", "ref", "sensor")] != old[:3]:
                raise ValueError("sensor drift")
            if not np.array_equal(row, sum(by_zone[clock, seed, z] for z in zones)):
                raise ValueError("nonexclusive regions")
        tables["sensor_zones"].append(dict(room=n, clock=clock, seed=seed, zone=label, **totals))


def score_bonn(seq, trials, origin, backend, tables, logs):
    for mode, (states, trace) in trials.items():
        errors = []
        for rec, (uid, dt, pixels, est) in zip(seq.maps, trace, strict=True):
            if rec["id"] != uid:
                raise ValueError("pose mismatch")
            if est is not None:
                relative = np.linalg.solve(origin, np.asarray(rec["T_wc"]))
                errors.append(np.linalg.norm(relative[:3, 3] - np.asarray(est)[:3, 3]))
        for clock in ("arrival", "final"):
            hits, mses, valid = [], [], 0
            for i, q in enumerate(seq.scoring()):
                field = states[i if clock == "arrival" else -1]
                expected = logs["keep"][clock]["per_view"][i] if mode == "archive" else None
                _, correct, mse = render(backend, field, q, np.linalg.inv(origin) @ q.pose, expected)
                hits.append(correct)
                mses.append(mse)
                valid += (q.depth > 0).sum()
            tables["sensor_bonn"].append(dict(
                alignment=mode, clock=clock, inputs=len(trace), accepted=len(errors),
                depth_after_rgb=sum(t > 0 for _, t, _, _ in trace),
                max_wait_ms=round(1000 * max(t for _, t, _, _ in trace), 4),
                valid_depth=sum(p for _, _, p, _ in trace), final_points=len(states[-1]["ids"]),
                translation_rmse_mm=round(1000 * np.sqrt(np.mean(np.square(errors))), 4),
                valid=valid, correct10=sum(h[0] for h in hits), correct5=sum(h[1] for h in hits),
                psnr_db=round(-10 * np.log10(np.mean(mses)), 6)))


def unassisted_inputs(work, mode):
    """Construct packets from the two raw indices and static calibration only."""
    import cv2
    from splatgain.stream import SensorFrame, RGBDStream
    if mode not in ("identity", "previous"):
        raise ValueError("unknown unassisted alignment")
    root = work / "real/bonn/static_close_far"
    times, paths = bonn._images(root, "rgb")
    depth_times, depths = bonn._images(root, "depth")
    mx, my = cv2.initUndistortRectifyMap(bonn.K, bonn.DIST, None, bonn.K, (640, 480), cv2.CV_32FC1)
    rays = bonn._depth_rays()
    cv2.setRNGSeed(2407)
    system = RGBDStream(stride=4, max_additions=3072)
    history, items, seen = [], [], set()
    for i, key in enumerate(bonn.CLIP):
        if i % 4 == 3:
            continue
        t = times[key]
        j = int(np.argmin(abs(depth_times - t)))
        dt = depth_times[j] - t
        if abs(dt) > .02 or j in seen:
            raise ValueError("depth timestamp mismatch")
        seen.add(j)
        rgb = cv2.imread(str(root / paths[key]), cv2.IMREAD_COLOR)
        rgb = cv2.remap(rgb, mx, my, cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.
        codes = cv2.imread(str(root / depths[j]), cv2.IMREAD_UNCHANGED)
        step = motion(history, t, dt) if mode == "previous" else np.eye(4)
        z = bonn.align_depth(codes, rays, step, np.eye(4))
        z = np.rint(1000 * np.where((z >= .12) & (z <= 8), z, 0.)) / 1000.
        f = SensorFrame(f"{key:04d}", float(t), bonn.K.copy(), rgb, z)
        items.append(f)
        if mode == "previous":
            row = system.push(f)
            if not row["committed"]:
                raise ValueError(f"motion estimate lost {f.uid}")
            history.append((f.time, np.asarray(row["pose"])))
    return items


def branch(items, agent):
    import cv2
    from splatgain.stream import RGBDStream
    cv2.setRNGSeed(2407)
    system = RGBDStream(stride=4, max_additions=3072)
    states, trace, events = [], [], []
    for index, f in enumerate(items):
        row = system.push(f)
        if not row["committed"]:
            raise ValueError(f"lost {f.uid}")
        pose = np.asarray(row["pose"])
        event = agent.update(system.mapper, f, pose) if agent is not None else None
        field = system.mapper._state()
        trace.append(digest(pose, field["center"], field["ids"], field["rgb"]))
        if index % 3 == 2:
            states.append({k: field[k] for k in KEYS})
            if event:
                events.append(event)
    return states, trace, events


def live_bonn(work, mode, tables):
    """Seal all sensor-only branches before opening any query or pose manifest."""
    from experiments.s3_trace import sensor
    from experiments.s6_decisions import load
    from splatgain.multiview import Probe
    from splatgain.online import StreamPolicy
    from splatgain.real.sequence import Sequence
    folders = SimpleNamespace(local=work/"s5/local01", upper=work/"s5/gate01",
                              gate=work/"s6/gate01", value=work/"s6/value01",
                              experts=work/"s6/experts01")
    probe = Probe(work / "s7/sensor/native")
    items = unassisted_inputs(work, mode)
    fingerprint = digest(*(digest(f.K, f.rgb, f.depth).encode() for f in items))
    branches = {("keep", 0): branch(items, None)}
    for seed in SEEDS:
        restored = load(folders, "bonn", seed)
        # Drop the old replay predictions and held scene selection records.
        params = {k: restored[k] for k in ("base", "gates", "experts", "cost")}
        params["values"] = {}
        sites = None
        for method, rule, kind in (("attention", "fixed", "attention"),
                                   ("mlp", "fixed", "mlp"), ("local", "base", "attention")):
            agent = StreamPolicy(params, probe, seed, (rule, kind, "normal"), "middle2")
            result = branch(items, agent)
            if result[1] != branches["keep", 0][1]:
                raise ValueError("tracking or center drift")
            members = [(e["cohort"], e["local"]) for e in result[2]]
            if method == "attention":
                first = members
                sites = [e["groups"] for e in result[2]]
            elif members != first:
                raise ValueError("different candidates or local actions")
            if method == "mlp" and [e["groups"] for e in result[2]] != sites:
                raise ValueError("different selected sites")
            branches[method, seed] = result
        print(mode, seed, "sealed", flush=True)
    seq = Sequence(work / "real/bonn/sequence.json", 1)
    expected = json.loads((S6 / "cap/bonn.json").read_bytes())["manifest"]
    if seq.sha != expected or [(f.uid, f.time) for f in items] != [
            (r["id"], r["timestamp"]) for r in seq.maps]:
        raise ValueError("different sequence")
    origin = np.asarray(seq.maps[0]["T_wc"])
    backend = Tiled("cpu", build_dir=work / "s7/sensor/native")
    queries = seq.scoring()
    observed = dict(sensor("bonn", seq))
    for clock in ("arrival", "final"):
        for (method, seed), (states, trace, events) in branches.items():
            valid, hits, mses = 0, [], []
            shifts10 = np.zeros(9, np.int64)
            if method == "keep":
                base = []
            for i, q in enumerate(queries):
                field = states[i if clock == "arrival" else -1]
                z, pair, mse = render(backend, field, q, np.linalg.inv(origin) @ q.pose)
                if method == "keep":
                    base.append(z)
                raw = observed[q.uid]
                good = q.depth > 0
                common = good & (raw >= .12) & (raw <= 8)
                shifts10 += counts(delta(base[i], z, q.depth), delta(base[i], z, raw), common)
                valid += good.sum()
                hits.append(pair)
                mses.append(mse)
            correct10, correct5 = np.sum(hits, axis=0)
            psnr = -10 * np.log10(np.mean(mses))
            if method == "keep":
                old10, old5, old_psnr = correct10, correct5, psnr
            linked = unpack(shifts10)
            tables[f"sensor_live_{mode}"].append(dict(
                alignment=mode, clock=clock, method=method, seed=seed, inputs=len(trace),
                points=len(states[-1]["ids"]), selected=sum(len(e["groups"]) for e in events),
                changed=sum(e["changed"] for e in events), valid=valid, correct10=correct10,
                correct5=correct5, net10=correct10-old10, net5=correct5-old5,
                psnr_db=round(psnr, 6), dpsnr=round(psnr-old_psnr, 6),
                common=linked["rays"], ref_common=linked["ref"], sensor_common=linked["sensor"],
                ref_missing=correct10-old10-linked["ref"], packets=fingerprint,
                actions=digest(np.array([e["actions"] for e in events], dtype="S48"))))
            print(mode, method, seed, clock, correct10, correct10-old10, flush=True)


def save(tables, output):
    output.mkdir(exist_ok=True, parents=True)
    for key, rows in tables.items():
        with (output / f"{key}.csv").open("x", encoding="utf8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def run(work, output, live):
    import torch
    import cv2
    from experiments.s4_deadline import frames
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    tables = defaultdict(list)
    if live:
        live_bonn(work, live, tables)
        save(tables, output)
        return
    backend = Tiled("cpu", build_dir=work / "s7/sensor/native")
    for n in DEV:
        seq, items, origin, factor = frames(n, work)
        receipt = json.loads((S6 / "cap" / f"{n}.json").read_bytes())
        if seq.sha != receipt["manifest"]:
            raise ValueError("manifest drift")
        logs = receipt["arms"]
        states = frozen(items, logs)
        if n == "bonn":
            score_bonn(seq, bonn_replay(seq, items), origin, backend, tables, logs)
            print(tables["sensor_bonn"], flush=True)
        compare(n, seq, states, logs, origin, factor, backend, tables)
        print(n, "checked", len(seq.queries), flush=True)
    save(tables, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "work")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live", choices=("identity", "previous"))
    args = parser.parse_args()
    run(args.work, args.output, args.live)
