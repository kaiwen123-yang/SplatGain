"""Offline audit after the online trajectory and all revisions are closed."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track import rectangular
from experiments.v3_track_common import compare
from experiments.v3_track_report import controls
from splatgain.v3.tum import pairs, poses, role, verify_track
from splatgain.v3_track import change


def read_if(path):
    return read(path) if path.exists() else []


def pose(value):
    T = np.asarray(json.loads(value), float)
    if (T.shape != (4, 4) or not np.isfinite(T).all() or
            not np.allclose(T[3], [0., 0., 0., 1.]) or
            not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1.e-6) or
            np.linalg.det(T[:3, :3]) <= 0):
        raise ValueError("invalid camera")
    return T


def check_edits(issued, events, edits, limit, final):
    """Replay only changes visible by each push. Verify the complete anchor ledger."""
    grouped = defaultdict(list)
    for r in edits:
        grouped[int(r["index"])].append(r)
    if sorted(grouped) != list(grouped) or set(grouped)-set(issued):
        raise ValueError("invalid edit time")
    result = {}
    for r in events:
        i = int(r["index"])
        batch = grouped.get(i, [])
        if len(batch) != int(r["n_revisions"]):
            raise ValueError("lost revision")
        anchors = set()
        for update in batch:
            j = int(update["anchor"])
            if i % 8 or j not in result or j in anchors or not 0 < i-j <= 8*limit:
                raise ValueError("revision scope")
            if not np.array_equal(result[j], pose(update["before"])):
                raise ValueError("stale historical version")
            result[j] = pose(update["after"])
            anchors.add(j)
        if i in issued and i % 8 == 0:
            result[i] = issued[i]
    if list(result) != list(final) or not all(np.array_equal(result[i], final[i]) for i in result):
        raise ValueError("terminal anchors do not match replay")
    return result


def new_run(scene, arm, source, packets, truth, tables):
    folder = source/scene/arm
    summary, = read(folder/"done.csv")
    track = read(folder/"track.csv")
    issued = verify_track(packets, track)
    events = read(folder/"events.csv")
    outcomes = {int(r["index"]): r for r in events}
    if len(outcomes) != len(events) or len(events) != len(track):
        raise ValueError("incomplete ledger")
    for event, row in zip(events, track, strict=True):
        if event["index"] != row["index"] or int(event["accepted"]) != bool(row["T_wc"]):
            raise ValueError("input or acceptance mismatch")
    edits = read_if(folder/"revisions.csv")
    final = {int(r["index"]): pose(r["T_wc"]) for r in read(folder/"final.csv")}
    check_edits(issued, events, edits, int(summary["horizon"]), final)
    tag = dict(scene=scene, arm=arm)
    if len(issued) != int(summary["accepted"]) or len(edits) != int(summary["revisions"]):
        raise ValueError("inconsistent run counts")
    if max(int(r.get("cache") or 0) for r in events) > int(summary["capacity"]):
        raise ValueError("cache overflow")
    for r in events:
        i = int(r["index"])
        if i % 8 == 0 or r["recovery"] != "none" or i not in issued:
            tables["events"].append({**tag, **r})
    groups = defaultdict(list)
    for r in read_if(folder/"loops.csv"):
        groups[int(r["index"])].append(r)
    for i, rows in groups.items():
        for r in rows:
            tables["loops"].append({**tag, "decision": outcomes[i]["loop"], **r})
    better = worse = turning = rotation_worse = 0
    anchor = next(i for i in issued if i in truth)
    for r in edits:
        k = int(r["anchor"])
        record = {**tag, **{key: v for key, v in r.items() if key not in ("before", "after")}}
        if k in truth:
            target = issued[anchor] @ np.linalg.solve(truth[anchor], truth[k])
            for state in ("before", "after"):
                m, rad = change(target, pose(r[state]))
                record[state+"_m"], record[state+"_deg"] = m, np.degrees(rad)
            better += int(record["after_m"] < record["before_m"])
            worse += int(record["after_m"] > record["before_m"])
            turning += int(record["after_deg"] < record["before_deg"])
            rotation_worse += int(record["after_deg"] > record["before_deg"])
        tables["changes"].append(record)
    duration = np.array([float(r["dt_ms"]) for r in events])
    by = Counter(r["recovery"] for r in events)
    tables["runs"].append(dict(scene=scene, arm=arm, mode=summary["mode"], attempts=len(track),
                               accepted=len(issued), anchored=len(final), restored=by["R0"],
                               wide=by["wide"], relocation=by["archive"],
                               direct=sum(r.get("prior") == "direct" for r in events),
                               verified=sum(r["window"] == "accept" for r in events),
                               ba=sum(r["ba"] == "accept" for r in events),
                               loops=sum(r["loop"] == "accepted" for r in events),
                               revisions=len(edits), anchors_changed=len({r["anchor"] for r in edits}),
                               peak_cache=max(int(r.get("cache") or 0) for r in events),
                               max_batch=max(int(r["n_revisions"]) for r in events),
                               oldest_pairs=max((int(r["age"]) for r in edits), default=0),
                               trans_better=better, trans_worse=worse, rot_better=turning, rot_worse=rotation_worse,
                               map_used=sum(int(r["map_used"]) for r in events),
                               map_accepted=sum(int(r["map_accepted"]) for r in events),
                               wall_s=summary["elapsed_s"], p50_ms=np.percentile(duration, 50),
                               p95_ms=np.percentile(duration, 95), p99_ms=np.percentile(duration, 99)))
    return issued, final, track


def collect(root, source, stage1, scenes, arms):
    tables = defaultdict(list)
    for scene in scenes:
        path = root/("rgbd_dataset_freiburg"+scene)
        key = scene[2:] if scene in ("1_desk", "1_xyz") else scene
        packets, _ = pairs(path)
        traces = {a: v for a, v in controls(path, packets, stage1/"base", key) if a in ("C0", "C2")}
        traces["C7"] = read(stage1/"track"/key/"C7"/"track.csv")
        issued = {arm: verify_track(packets, rows) for arm, rows in traces.items()}
        valid = {i: t for i, (t, _, _) in enumerate(packets) if role(i, 40) == "sensor"}
        ref = poses(path, valid.values())
        truth = {i: ref[t] for i, t in valid.items() if t in ref}
        anchors = {a: {i: T for i, T in trace.items() if i % 8 == 0} for a, trace in issued.items()}
        for arm in arms:
            issued[arm], final, traces[arm] = new_run(scene, arm, source, packets, truth, tables)
            anchors[arm] = {i: T for i, T in issued[arm].items() if i % 8 == 0}
            anchors[arm+"_revised"] = final
        for arm, rows in traces.items():
            for r in rows:
                if not r["T_wc"]:
                    tables["failures"].append(dict(scene=scene, arm=arm, index=r["index"], status=r["status"]))
        for label, predictions, count in (("issued", issued, len(valid)), ("anchors", anchors, (len(packets)+7)//8)):
            for row in compare(truth, predictions, count):
                tables[label].append(dict(scene=scene, **row))
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage1", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["full"])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = collect(args.root, args.source, args.stage1, args.scenes, args.arms)
    args.output.mkdir(exist_ok=False, parents=True)
    for key, rows in data.items():
        if rows:
            save(args.output/(key+".csv"), rectangular(rows))
