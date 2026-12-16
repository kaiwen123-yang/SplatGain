"""Validate matched trajectories, pool counts only once and retain all rooms and views."""
from argparse import ArgumentParser
import csv
from math import fsum, log10
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOMS = ("bonn", "vista", "vista_new", "vista_b3", "meeting")
CLOCKS = ("arrival", "final")
COUNT = ("all_ok10", "all_ok5", "all_ok2", "all_near", "all_miss", "edge_ok10",
         "obj_ok10", "obj_ok5", "obj_ok2", "obj_near", "obj_miss")
SUPPORT = ("channels", "all_rays", "edge_rays", "obj_rays")
PRE = ["standard"]+[f"{m}_{op}" for m in ("tracks","local","spread") for op in ("reset","pass")]
JOINT = ["standard"]+[f"{m}_{p}_{op}" for m in (
    "pose_off","pose_on","sequential","profile","all_refit","branch")
    for p in ("frozen","refresh") for op in ("reset","pass")]
ARMS = JOINT + PRE[1:]


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def index(rows, keys, expected):
    result = {tuple(r[k] for k in keys):r for r in rows}
    if len(rows) != len(result) or set(result) != expected:
        raise ValueError("duplicate, missing or unexpected cases")
    return result


def pool(arm, room, clock, rows):
    trials, refs = zip(*rows, strict=True)
    out = dict(room=room, clock=clock, arm=arm, views=len(rows))
    for f in (*SUPPORT, *COUNT):
        have = [r for r in trials if r[f] != ""]
        value = sum(int(r[f]) for r in have)
        if f in COUNT:
            value -= sum(int(r[f]) for r in refs if r[f] != "")
        out[f] = value if have else ""
    out["all_far"] = -sum(out[k] for k in ("all_ok10","all_miss","all_near"))
    for field in ("sse", "obj_sse"):
        def total(group):
            return fsum(float(r[field]) for r in group if r[field] != "")
        out[field.replace("sse","psnr_db")] = (
            round(10*log10(total(refs)/total(trials)),7) if total(trials) and total(refs) else "")
    for k in ("repair","harm"):
        out[k] = sum(int(r[k]) for r in trials)
    out["wins10"] = sum(int(a["all_ok10"]) > int(b["all_ok10"]) for a,b in rows)
    out["losses10"] = sum(int(a["all_ok10"]) < int(b["all_ok10"]) for a,b in rows)
    return out


def collect(folder, rooms=ROOMS):
    pairs = {}
    comparisons, same = 0, 0
    for room in rooms:
        n = 8 if room=="bonn" else 12 if room=="vista" else 6
        prev = read(ROOT/f"results/s8/repeated_{room}.csv")
        controls = {(r["step"], r["clock"]):r for r in prev if r["arm"]=="standard"}
        steps = [str(3*i+2) for i in range(n)]
        check, baseline = {}, {}
        for prefix, methods in (("", JOINT), ("prealign_",PRE)):
            events = read(folder/f"{prefix}events_{room}.csv")
            requested = [str(i) for i in range(3*n)] if prefix else steps
            trace = index(events, ("arm","step"), {(a,t) for t in requested for a in methods})
            paths = read(folder/f"{prefix}scores_{room}.csv")
            scores = index(paths, ("arm","clock","step"), {
                (a,c,t) for a in methods for c in CLOCKS for t in steps})
            if any(r["room"] != room for r in events+paths):
                raise ValueError("wrong room")
            for t in steps:
                for a in methods:
                    e = trace[a,t]
                    if e.get("matches_s8"):
                        comparisons += 1
                        same += int(e["matches_s8"])
                    k = (e["timestamp"],e["input_id"],e["uid"])
                    if check.setdefault(t,k) != k:
                        raise ValueError("different input")
                    for c in CLOCKS:
                        r, b = scores[a,c,t], scores["standard",c,t]
                        final = t if c=="arrival" else steps[-1]
                        original = controls[t,c]
                        if r["state"] != trace[a,final]["state"] or r["map_step"]!=final:
                            raise ValueError("map readout drift")
                        # Both families must have exactly the same S9 control.
                        # Bonn's regenerated Leica reference has slightly different
                        # rasterization. Keep S8 independently and publish every delta.
                        paired = baseline.setdefault((c,t),b)
                        if paired!=b or any(r[f]!=b[f] for f in ("query",*SUPPORT)):
                            raise ValueError("different S9 control or support")
                        if any(b[f]!=original[f] for f in ("query","state","points","channels")):
                            raise ValueError(f"control state drift in {room}, {c}, {t}")
                        if room!="bonn" and any(b[f]!=original[f] for f in (*SUPPORT,*COUNT)):
                            raise ValueError("different VisTa3D control geometry")
                        if int(r["repair"])-int(r["harm"]) != int(r["all_ok10"])-int(b["all_ok10"]):
                            raise ValueError("broken conservation")
                        if a!="standard" or not prefix:
                            pairs[room,c,a,t] = r,b
    summary = []
    for group in (*rooms,"vista4","all"):
        for clock in CLOCKS:
            active = [r for r in rooms if group in (r,"all") or (group=="vista4" and r!="bonn")]
            if not active:
                continue
            for a in ARMS:
                rows = [pair for (r,c,m,t),pair in pairs.items() if r in active and c==clock and a==m]
                summary.append(pool(a,group,clock,rows))
    return summary, comparisons, same


def reproduction(folder):
    """Per-view S9 minus S8, including support differences. Never pool across versions."""
    mapping = {"standard":"standard","branch_frozen_reset":"reset",
               "branch_frozen_pass":"branch","branch_refresh_pass":"refresh",
               "profile_frozen_pass":"profile","sequential_frozen_pass":"sequential"}
    for room in ROOMS:
        ref = {(r["arm"],r["query"],r["clock"]):r for r in read(ROOT/f"results/s8/repeated_{room}.csv")}
        for row in read(folder/f"scores_{room}.csv"):
            if row["arm"] not in mapping:
                continue
            old = ref[mapping[row["arm"]],row["query"],row["clock"]]
            if row["step"]!=old["step"]:
                raise ValueError("S8 clock drift")
            delta = {k:int(row[k])-int(old[k]) if row[k] else "" for k in (*SUPPORT,*COUNT,"points")}
            yield dict(room=room,arm=row["arm"],query=row["query"],clock=row["clock"],
                       same_state=int(row["state"]==old["state"]),**delta,
                       sse=float(row["sse"])-float(old["sse"]))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT/"results/s9")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audit",type=Path)
    args = p.parse_args()
    rows, total, matched = collect(args.source)
    print("S8 identical batch states", matched, "of", total)
    save(args.output,rows)
    if args.audit:
        save(args.audit,list(reproduction(args.source)))
