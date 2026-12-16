"""Replay frozen S6 service times, with actual acquisition timestamps and matched stale maps."""
from argparse import ArgumentParser
from bisect import bisect_right
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
S6 = ROOT / "results/s6"
ROOMS = ("bonn", "vista", "vista_new", "vista_b3", "meeting")
SEEDS = (11, 29, 47)


def fifo(elapsed, releases, deadlines):
    """Per-query last completed map input, capped before the query even for zero duration."""
    n = len(elapsed)
    if (not n or n != len(releases) or n != 3 * len(deadlines)
            or not all(np.isfinite(v).all() for v in (elapsed, releases, deadlines))
            or min(elapsed) < 0 or (np.diff(releases) <= 0).any()):
        raise ValueError("invalid service times or releases")
    end = []
    for cost, t in zip(elapsed, releases, strict=True):
        end.append(max(end[-1], t) + cost if end else t + cost)
    latest, slack = [], []
    for j, deadline in enumerate(deadlines):
        count = 3 * j + 3
        if deadline <= releases[count - 1] or (count < n and deadline > releases[count]):
            raise ValueError("query does not follow the expected three map inputs")
        latest.append(bisect_right(end, deadline, hi=count) - 1)
        slack.append(deadline - end[count - 1])
    return latest, slack


def uniform(elapsed, period):
    return fifo(elapsed, [period * i for i in range(len(elapsed))],
                [period * i for i in range(3, len(elapsed) + 1, 3)])


def audit(doc):
    """Independent chronology and accounting check for every timed S6 arm."""
    arms, runs = doc["arms"], doc["timing"]
    keep = arms["keep"]
    order, reverse = doc["orders"]
    if (set(arms) != set(runs) or set(arms) != set(doc["deadlines"])
            or order != list(arms) or order[::-1] != reverse):
        raise ValueError("order or arm mismatch")
    expected = keep["arrival"]["per_view"]
    valid = sum(keep["arrival"]["counts"]["10"])
    for key, arm in arms.items():
        if arm["centres"] != keep["centres"] or len(runs[key]) != 2:
            raise ValueError("trajectory or timing mismatch")
        for stage in ("arrival", "final"):
            views = arm[stage]["per_view"]
            if [v[0] for v in views] != [v[0] for v in expected]:
                raise ValueError("wrong queries")
            for col, cm in enumerate(("10", "5"), 1):
                counts = arm[stage]["counts"][cm]
                if sum(counts) != valid or sum(v[col] for v in views) != counts[1]:
                    raise ValueError("inconsistent denominator or score")
        for trial, recorded in zip(runs[key], doc["deadlines"][key], strict=True):
            for p in (100, 150):
                idx, _ = uniform(trial["elapsed"], p)
                d = recorded[str(p)]
                if (idx != d["latest"] or len(idx) != len(expected)
                        or np.sum(d["per_view"], axis=0).tolist() != d["correct"]):
                    raise ValueError("deadline mismatch")
                for j, (r, pair) in enumerate(zip(idx, d["per_view"], strict=True)):
                    if (r == 3*j+2 and pair != arm["arrival"]["per_view"][j][1:3]
                            or r < 0 and pair != [0, 0]):
                        raise ValueError("unavailable or inconsistent prefix")
    if doc["part"] == "follow":
        s = doc["seeds"][0]
        paths = [arms[f"{k}_middle2_{s}"]["events"] for k in ("fixed", "fixed_mlp", "fixed_wrong")]
        for step in zip(*paths, strict=True):
            if any(any(e[k] != step[0][k] for k in ("local", "cohort", "groups")) for e in step):
                raise ValueError("unmatched expert sites")
    return len(arms) * 4 * len(expected)


def receipts(room):
    docs = {}
    for part in ("budget", "follow"):
        for seed in SEEDS:
            name = part + str(seed)
            docs[name] = json.loads((S6 / name / (room + ".json")).read_bytes())
    if room == "vista_new":
        repeat = json.loads((S6 / "sensitivity/vista_new.json").read_bytes())
        if repeat["arms"] != docs["follow47"]["arms"]:
            raise ValueError("repeat changed edit path")
        docs["repeat47"] = repeat
    anchor = docs["follow11"]
    for doc in docs.values():
        if doc["manifest"] != anchor["manifest"] or doc["arms"]["keep"] != anchor["arms"]["keep"]:
            raise ValueError("unmatched sensor stream or control map")
    return docs


def base_states(items):
    """Track once. This is valid only while the centre association ignores all edited fields."""
    import cv2
    from splatgain.stream import RGBDStream
    from splatgain.real.sequence import Frame, digest
    from splatgain.birth import regions
    from splatgain.footprint import radius
    cv2.setRNGSeed(2407)
    stream = RGBDStream(stride=4, max_additions=3072)
    snapshots, hashes = [], []
    start = 0
    for t, f in enumerate(items):
        row = stream.push(f)
        if not row["committed"]:
            raise ValueError("tracking loss")
        T = np.asarray(row["pose"])
        state = stream.mapper._state()
        hashes.append(digest(T, state["ids"], state["center"], state["rgb"]))
        edit = None
        if t % 3 == 2:
            K = f.K.copy()
            K[:2, 2] -= 1
            K[:2] /= 4
            view = Frame(f.uid, f.time, K, T, f.rgb[1::4, 1::4], f.depth[1::4, 1::4])
            g = regions(state, start, view)
            edit = (view, g, radius(state, g))
            start = len(g)
        snapshots.append((state, edit))
    return snapshots, digest(np.asarray(hashes, dtype="S64"))


def replay(snapshots, arm, key):
    """Apply frozen commands, checking each stored batch digest before any scoring."""
    from splatgain.real.sequence import digest
    from splatgain.birth import apply, assignment
    from splatgain.duration import advance, remember
    memory, states, pending = [], [], []
    for t, (base, edit) in enumerate(snapshots):
        state = dict(base)
        if t and key != "keep":
            n = len(states[-1]["ids"])
            for k in ("log_scale", "opacity_logit", "orientation"):
                state[k] = np.concatenate((states[-1][k], base[k][n:]))
        # A tentative publication has fused this input but has not yet processed
        # expirations, decisions or expert work for this group. Edits are copy-on-write.
        pending.append(state)
        if edit:
            view, g, r = edit
            j = t // 3
            event = (dict(state=arm["states"][j], actions=arm["actions"][j])
                     if key == "strong" else arm["events"][j])
            if key != "keep":
                code = assignment(g, np.array(list(map(int, event["actions"]))))
                if key != "strong":
                    if digest(g) != event["cohort"]:
                        raise ValueError("candidate drift")
                    state, memory, retired, _ = advance(memory, j, state, base["counts"], view, "middle2")
                    if retired != event["retired"]:
                        raise ValueError("retirement drift")
                    old = remember(j, state, g, base["counts"], code, r)
                    if old:
                        memory.append(old)
                state = apply(state, code, view.pose[:3, :3])
            if digest(*state.values()) != event["state"]:
                raise ValueError(("map drift", key, t))
        states.append(state)
    return states, pending


def schedules(trial, releases, deadlines, probe):
    elapsed = trial["elapsed"]
    for period in (100, 150):
        yield str(period), uniform(elapsed, period)
    yield "trace", fifo(elapsed, releases, deadlines)
    if probe:
        # Counterfactual service only. Identical maps, including the original expert edits.
        for cut in (.5, 1.):
            adjusted = elapsed.copy()
            for j, entry in enumerate(trial["edits"]):
                adjusted[3*j+2] -= cut * entry.get("geometry_ms", 0)
            yield f"100_cut{int(100*cut)}", uniform(adjusted, 100)


def split(full, full_keep, delivered, matched_keep, delivered_keep):
    """Additive difference in correct rays. Compare the base maps at both delivered indices."""
    gain = full - full_keep
    delay = matched_keep - delivered_keep
    change = delivered - matched_keep - gain
    return gain, delay, change


def provisional(trial, idx, slack, reserve):
    """Which third frames could have published the fused version before editing?"""
    if reserve < 0 or not np.isfinite(reserve):
        raise ValueError("invalid publication margin")
    use = []
    for j, (r, dt, entry) in enumerate(zip(idx, slack, trial["edits"], strict=True)):
        ms = entry.get("decision_ms", 0.)
        if not np.isfinite(ms) or not 0 <= ms <= trial["elapsed"][3*j+2]:
            raise ValueError("decision outside service interval")
        # The finish time minus the decision duration still charges the final
        # render. No publication while the preceding input is itself incomplete.
        use.append(r == 3*j+1 and dt < 0 and dt + ms >= reserve)
    return np.asarray(use)


def run(room, docs, work, backend):
    from experiments.s4_deadline import frames
    from splatgain.decision import CORRECT, _states
    seq, items, origin, factor = frames(room, work)
    snapshots, centres = base_states(items)
    ctrl = docs["follow11"]["arms"]["keep"]
    if centres != ctrl["centres"] or seq.sha != docs["follow11"]["manifest"]:
        raise ValueError("stream mismatch")
    base, _ = replay(snapshots, ctrl, "keep")
    queries = seq.scoring()
    releases = [1000*(f.time-items[0].time) for f in items]
    deadlines = [1000*(q.time-items[0].time) for q in queries]
    masks = [q.depth > 0 for q in queries]
    valid = sum(int(m.sum()) for m in masks)
    if valid != sum(ctrl["arrival"]["counts"]["10"]):
        raise ValueError("reference changed")
    cache = {}

    def read(states, i, r):
        if r < 0:
            return np.zeros(2, dtype=int)
        # Maps sharing the same edited tensors at this input have identical remaining fields.
        from splatgain.real.sequence import digest
        field = states[r]
        token = (i, r, digest(field["orientation"], field["log_scale"], field["opacity_logit"]))
        if token not in cache:
            q = queries[i]
            pose = np.linalg.inv(origin) @ q.pose
            pose[:3, 3] *= factor
            z = backend(field, q.K, pose, q.size)[0][..., 5][masks[i]]
            if not np.isfinite(z).all() or (z < 0).any():
                raise ValueError("invalid render")
            z = np.where(z > 0, z, np.inf)
            ref = q.depth[masks[i]].astype(float)
            cache[token] = np.array([np.count_nonzero(_states(z, ref, tol) == CORRECT)
                                     for tol in (.10, .05)])
        return cache[token]

    def scorer(states):
        memo = {}
        def lookup(idx):
            for i, r in enumerate(idx):
                if (i, r) not in memo:
                    memo[i, r] = read(states, i, r)
            return np.stack([memo[i, r] for i, r in enumerate(idx)])
        return lookup

    targets = np.arange(2, len(items), 3)
    base_scores = scorer(base)
    full_keep = base_scores(targets)
    for source, doc in docs.items():
        if doc["part"] == "budget" and source != "budget11":
            continue
        clocks = [dict(schedules(t, releases, deadlines, doc["part"] == "follow"))
                  for t in doc["timing"]["keep"]]
        seed = doc["seeds"][0]
        for key, arm in doc["arms"].items():
            if doc["part"] == "budget" and key not in ("keep", "strong"):
                continue
            states, pending = (base, base) if key == "keep" else replay(snapshots, arm, key)
            scores, tentative = scorer(states), scorer(pending)
            full = scores(targets)
            if full.tolist() != [v[1:3] for v in arm["arrival"]["per_view"]]:
                raise ValueError("full-prefix score drift")
            for rep, trial in enumerate(doc["timing"][key]):
                for clock, (idx, slack) in schedules(trial, releases, deadlines, doc["part"] == "follow"):
                    delivered = scores(idx)
                    if clock in ("100", "150") and delivered.tolist() != doc["deadlines"][key][rep][clock]["per_view"]:
                        raise ValueError("stale score drift")
                    control = base_scores(clocks[rep][clock][0])
                    margins = (None, 0, 5, 10) if clock == "100" else (None, 5) if clock == "trace" else (None,)
                    for margin in margins:
                        use = (np.zeros(len(idx), dtype=bool) if margin is None
                               else provisional(trial, idx, slack, margin))
                        published = delivered.copy()
                        if use.any():
                            published[use] = tentative(np.where(use, targets, -1))[use]
                        effective = np.where(use, targets, idx)
                        gain, lost, change = split(full, full_keep, published, base_scores(effective), control)
                        gap = targets - effective
                        row = dict(source=source, room=room, seed=seed, order=rep+1,
                                   clock=clock if margin is None else f"{clock}_publish{margin}",
                                   arm=key.removesuffix(f"_{seed}"), queries=len(idx), valid=valid,
                                   provisional=use.sum(), stale=int((gap > 0).sum()), lag_sum=gap.sum(),
                                   lag_max=gap.max(), max_full_late_ms=round(max(0., -min(slack)), 4))
                        for j, tol in enumerate((10, 5)):
                            for name, counts in (("score", published), ("keep", control), ("full_gain", gain),
                                                 ("base_lag", lost), ("edit_lag", change)):
                                row[f"{name}{tol}"] = counts[:, j].sum()
                        yield row


def summary(path):
    """Build on both timing orders per room/seed. The repeated corridor is never pooled."""
    with path.open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    for window in ("follow", "replace", "budget11"):
        grouped = {}
        for row in data:
            source, room = row["source"], row["room"]
            if window == "budget11":
                use = source == window
            elif window == "replace" and room == "vista_new" and row["seed"] == "47":
                use = source == "repeat47"
            else:
                use = source.startswith("follow")
            if use:
                grouped.setdefault((row["clock"], row["arm"]), []).append(row)
        for (clock, arm), group in sorted(grouped.items()):
            out = dict(window=window, clock=clock, arm=arm)
            for name in ("queries", "valid", "provisional", "stale", "lag_sum"):
                out[name] = sum(int(r[name]) for r in group)
            out["lag_max"] = max(int(r["lag_max"]) for r in group)
            for tol in ("10", "5"):
                for prefix in ("score", "keep", "full_gain", "base_lag", "edit_lag"):
                    k = prefix + tol
                    out[k] = sum(int(r[k]) for r in group)
                out["pct"+tol] = round(100 * out["score"+tol] / out["valid"], 7)
                out["room_pct"+tol] = round(float(100*np.mean([
                    int(r["score"+tol])/int(r["valid"]) for r in group])), 7)
            for name, control in (("keep", "keep"), ("local", "local_middle2"), ("mlp", "fixed_mlp_middle2")):
                deltas = {}
                if (clock, control) in grouped:
                    for sign, sub in ((1, group), (-1, grouped[clock, control])):
                        for r in sub:
                            key = (r["room"], r["seed"])
                            deltas[key] = deltas.get(key, 0) + sign * int(r["score10"])
                for label, direction in (("wins", 1), ("ties", 0), ("losses", -1)):
                    out[f"{name}_{label}"] = (sum(int(np.sign(v) == direction) for v in deltas.values())
                                              if deltas else "")
            yield out


def export(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--summarize", type=Path, help="aggregate an existing delivery CSV without private inputs")
    args = p.parse_args()
    if args.output.exists():
        p.error("choose a new CSV")
    if args.summarize:
        export(args.output, list(summary(args.summarize)))
        return
    import cv2
    import torch
    from splatgain.tiled import Tiled
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    backend = Tiled("cpu", build_dir=args.work / "s7/delivery")
    rows = []
    for room in ROOMS:
        docs = receipts(room)
        n = sum(audit(doc) for doc in docs.values())
        rows.extend(run(room, docs, args.work, backend))
        print(room, "audited views", n, "cumulative rows", len(rows), flush=True)
    export(args.output, rows)


if __name__ == "__main__":
    main()
