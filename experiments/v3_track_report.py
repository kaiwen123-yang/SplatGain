"""Summarise precomputed v3 C trajectories and delayed anchor experiments.

This evaluator reads supplied poses only for already fixed runs. It archives
numeric diagnostics, without input images, model states or camera traces.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track import dump, metrics, rectangular
from experiments.v3_tum_guard import combine, difference, verify_track
from splatgain.v3.tum import pairs, poses


def controls(root, packets, base, scene):
    rows = read(base/f"{scene}_40/track.csv")
    yield "C0", rows
    partner = base/f"{scene}_kf/track.csv"
    if not partner.exists():
        return
    kf = read(partner)
    yield "C1", kf
    raw, direct = [verify_track(packets, r) for r in (rows, kf)]
    if set(raw) != set(direct) or 0 not in raw:
        return
    combined, _ = combine(raw, direct, {int(r["index"]): r["status"] for r in kf if r["T_wc"]})
    yield "C2", [dict(r, T_wc=dump(combined[int(r["index"])])) if r["T_wc"] else r
                 for r in rows]


def compare_links(root, packets, paths, events):
    """Selected anomalies and all other attempted direct links, offline check."""
    reference = poses(root, [t for t, _, _ in packets])
    refs = {i: reference[t] for i, (t, _, _) in enumerate(packets) if t in reference}
    est = {arm: verify_track(packets, trace) for arm, trace in paths.items()}
    current = {int(r["index"]): r for r in events}
    out = []
    previous = 0
    for row in paths["C1"]:
        i = int(row["index"])
        if i == 0 or i % 8 or i not in est["C1"]:
            continue
        control = current.get(i, {})
        link = dict(index=i, anchor=previous, status=row["status"],
                    decision=control.get("status", ""), fit_gain=control.get("gain", ""),
                    check_gain=control.get("test_gain", ""), agree=control.get("test_agree", ""),
                    blocks=control.get("test_blocks", ""), corr=control.get("correspondences", ""),
                    inliers=control.get("inliers", ""), cond=control.get("cond", ""))
        motions = {arm: np.linalg.solve(trace[previous], trace[i]) for arm, trace in est.items()
                   if previous in trace and i in trace}
        if "C0" in motions:
            m, rad = difference(motions["C0"], motions["C1"])
            link.update(conflict_mm=1000*m, conflict_deg=np.degrees(rad))
        if previous in refs and i in refs:
            truth = np.linalg.solve(refs[previous], refs[i])
            for arm, motion in motions.items():
                m, rad = difference(truth, motion)
                link.update({arm+"_mm": 1000*m, arm+"_deg": np.degrees(rad)})
        out.append(link)
        previous = i
    return out


def one(data, base, source, scene, tables):
    key = scene if scene not in ("desk", "xyz") else "1_"+scene
    root = data/f"rgbd_dataset_freiburg{key}"
    packets, counts = pairs(root)
    out = source/scene
    traces = dict(controls(root, packets, base, scene))
    for arm in ("C3", "C3W", "C4", "C5", "C7"):
        traces[arm] = read(out/arm/"track.csv")
    for arm, rows in traces.items():
        verify_track(packets, rows)
        flat = dict(scene=scene, pairs=counts["pairs"], **metrics(root, rows, arm))
        if arm in ("C3", "C3W", "C4", "C5", "C7"):
            events = read(out/arm/"events.csv")
            if arm == "C7":
                flat.update(closures=sum(r["status"] == "closure" for r in rows),
                            recovered=sum(r["status"] == "recovered" for r in rows),
                            checked=sum(r.get("wrong") != "" for r in events if "wrong" in r),
                            wrong=sum(int(r.get("wrong") or 0) for r in events))
                tables["loops"].extend(dict(scene=scene, **r) for r in events)
                tables["probes"].extend(dict(scene=scene, **r) for r in read(out/arm/"probes.csv"))
            else:
                flat.update(accepted_updates=sum(r["status"] == "accept" for r in events),
                            velocity_starts=sum(int(r.get("forecast") or 0) for r in events),
                            ba_steps=sum(r.get("ba") == "accept" for r in events))
                tables["events"].extend(dict(scene=scene, arm=arm, **r) for r in events)
        tables["trajectories"].append(flat)
        for row in rows:
            if not row["T_wc"]:
                tables["failures"].append(dict(scene=scene, arm=arm, index=row["index"], status=row["status"]))
    if "C1" in traces:
        audit = compare_links(root, packets, traces, read(out/"C3"/"events.csv"))
        tables["links"].extend(dict(scene=scene, **r) for r in audit)

    common = {}
    for arm in ("C0", "C3W", "C5", "C6R", "C6F", "C6", "C7"):
        path = out/(arm if arm.startswith("C6") else arm+"_map")
        if not (path/"summary.csv").exists():
            continue
        summary = read(path/"summary.csv")
        if any(int(r["views"])+int(r["missing"]) != counts["pairs"]//40 for r in summary):
            raise ValueError("incomplete query list")
        for row in summary:
            if row["arm"] != arm:
                raise ValueError("arm mismatch")
            row.setdefault("device", "cpu")
            tables["maps"].append(dict(scene=scene, **row))
        for row in read(path/"scores.csv"):
            ray_id = (row["index"], row["clock"])
            support = tuple(row[k] for k in ("rgb_time", "all_rays", "channels", "edge_rays"))
            if common.setdefault(ray_id, support) != support:
                raise ValueError("different reference support")
            tables["views"].append(dict(scene=scene, **row))
        if arm.startswith("C6"):
            tables["revisions"].extend(dict(scene=scene, arm=arm, **r)
                                       for r in read(path/"frames.csv") if r["anchor"])


def crosscheck(source):
    cpu, cuda = [read(source/name/"C6R"/"scores.csv") for name in ("desk", "cross")]
    if len(cpu) != len(cuda):
        raise ValueError("unpaired C6R check")
    for left, right in zip(cpu, cuda, strict=True):
        if set(left) != set(right) or left["mode"] != right["mode"]:
            raise ValueError("inconsistent schema")
        yield dict(index=left["index"], clock=left["clock"], fields=len(left),
                   different=sum(left[k] != right[k] for k in left))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--crosscheck", action="store_true")
    a = p.parse_args()
    tables = defaultdict(list)
    for scene in a.scenes:
        one(a.root, a.base, a.source, scene, tables)
    if a.crosscheck:
        tables["cpu_cuda"].extend(crosscheck(a.source))
    a.output.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        if rows:
            save(a.output/(name+".csv"), rectangular(rows))
