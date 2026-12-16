"""Recount S8-E receipts, without running a renderer or using any training data.

Input rows count executions. "distinct" counts source frames or held cameras
without repeated play orders. A 150 ms budget starts at each input's RGB
release; it does not define a held query's separate deadline. The query
scores describe offline renders of published maps. Comparisons are arm minus
async_attention on identical room, order, clock, device and held camera.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOMS = {"bonn": 24, "vista_new": 18}
ARMS = ("keep", "sync_attention", "async_local", "async_attention", "async_mlp")
REFERENCE = "async_attention"


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def timely(row, event):
    return bool(row[event]) and 0 <= int(row[event])-int(row["rgb"]) <= 150_000_000


def resolve(rows, count, deadline):
    """Only accept a version from the first count inputs, including at equality."""
    for i in range(count-1, -1, -1):
        for version in ("commit", "preview"):
            t = rows[i][version]
            if t and (deadline is None or int(t) <= deadline):
                return i+1, version
    return 0, "empty"


def load(folder, prefix, clocks):
    def key(row):
        return tuple(row[k] for k in ("room", "clock", "order", "arm"))

    expected = {(room, clock, order, arm) for room in ROOMS for clock in clocks
                for order in ("1", "2") for arm in ARMS}
    inputs = read(folder / (prefix+"inputs.csv"))
    if len(inputs) != len(expected) or {key(r) for r in inputs} != expected:
        raise ValueError("incomplete or duplicate runs")
    for room in ROOMS:
        if len({(r["packets"], r["centres"]) for r in inputs if r["room"] == room}) != 1:
            raise ValueError("different packet or centre histories")
    frames = {k: [] for k in expected}
    queries = {k: {} for k in expected}
    for r in read(folder / (prefix+"frames.csv")):
        frames[key(r)].append(r)
    for k, rows in frames.items():
        if [int(r["frame"]) for r in rows] != list(range(1, ROOMS[k[0]]+1)):
            raise ValueError("incomplete or unordered frames")
        for i, r in enumerate(rows, 1):
            if (r["edit"] != "none") != (i % 3 == 0 and k[3] != "keep"):
                raise ValueError("unexpected S8 edit schedule")
            if bool(r["commit"]) != (r["edit"] == "committed"):
                raise ValueError("commit mismatch")
            if r["refined"] == "1" and (not r["commit"] or int(r["read"]) < int(r["commit"])):
                raise ValueError("refined version unavailable at read")
    for q in read(folder / (prefix+"queries.csv")):
        k, n, stage = key(q), int(q["expected"]), q["readout"]
        if n not in range(3, ROOMS[k[0]]+1, 3) or stage not in ("deadline", "prefix"):
            raise ValueError("unknown query")
        deadline = int(q["deadline"]) if stage == "deadline" else None
        if (n, stage) in queries[k] or resolve(frames[k], n, deadline) != (int(q["latest"]), q["version"]):
            raise ValueError("duplicate or inconsistent query version")
        queries[k][n, stage] = q
    for k in expected:
        if len(queries[k]) != ROOMS[k[0]]//3*2:
            raise ValueError("missing held readout")
    return frames, queries


def summarize(device, clock, room, arm, frames, queries):
    runs = [(r, clock, order) for r in ROOMS if room in ("all", r) for order in ("1", "2")]
    rows = [f for k in runs for f in frames[k+(arm,)]]
    edits = [f for f in rows if f["edit"] != "none"]
    rates = {(len(fs)-1)*1e9/(int(fs[-1]["rgb"])-int(fs[0]["rgb"]))
             for k in runs for fs in [frames[k+(arm,)]]}
    out = dict(device=device, clock=clock, room=room, arm=arm,
               release_hz=round(next(iter(rates)), 5) if len(rates) == 1 else "",
               distinct_inputs=len({(f["room"], f["uid"]) for f in rows}),
               inputs=len(rows), renders150=sum(timely(f, "render") for f in rows),
               edit_slots=len(edits), commits150=sum(timely(f, "commit") for f in edits),
               edit_preview_renders150=sum(timely(f, "render") and f["refined"] == "0" for f in edits),
               edit_refined_renders150=sum(timely(f, "render") and f["refined"] == "1" for f in edits),
               distinct_queries=0, queries=0, query_current_commit=0, query_current_preview=0,
               query_older=0, query_empty=0, valid=0, prefix10=0, deadline10=0,
               delta10_vs_async_attention=0)
    compare = arm != "keep"
    paired = dict(same_committed_action=0, same_history_queries=0,
                  same_history_different_version=0, same_history_delta10=0)
    distinct = set()
    for k in runs:
        a, b = k+(arm,), k+(REFERENCE,)
        same = compare
        for n in range(3, ROOMS[k[0]]+1, 3):
            f, ref = frames[a][n-1], frames[b][n-1]
            if (f["uid"], f["rgb"]) != (ref["uid"], ref["rgb"]):
                raise ValueError("unpaired input")
            # Two failed commits leave the common expiry-only fallback in place.
            equal = bool(f["commit"] and ref["commit"]) and (f["cohort"], f["actions"]) == (
                ref["cohort"], ref["actions"])
            paired["same_committed_action"] += equal
            same = same and (equal or (not f["commit"] and not ref["commit"]))
            q, p = queries[a][n, "deadline"], queries[a][n, "prefix"]
            qr, pr = queries[b][n, "deadline"], queries[b][n, "prefix"]
            if len({(v["query"], v["valid"], v["deadline"]) for v in (q, p, qr, pr)}) != 1:
                raise ValueError("unpaired held view")
            distinct.add((k[0], q["query"]))
            out["queries"] += 1
            latest = int(q["latest"])
            which = "empty" if latest == 0 else "older" if latest < n else "current_"+q["version"]
            out["query_"+which] += 1
            out["valid"] += int(q["valid"])
            out["prefix10"] += int(p["correct10"])
            out["deadline10"] += int(q["correct10"])
            delta = int(q["correct10"])-int(qr["correct10"])
            out["delta10_vs_async_attention"] += delta
            if same:
                changed = (q["latest"], q["version"]) != (qr["latest"], qr["version"])
                if any(p[x] != pr[x] or (not changed and q[x] != qr[x]) for x in ("correct5", "correct10")):
                    raise ValueError("different scores under matched edit history and map version")
                paired["same_history_queries"] += 1
                paired["same_history_different_version"] += changed
                paired["same_history_delta10"] += delta
    out["distinct_queries"] = len(distinct)
    out.update(paired if compare else dict.fromkeys(paired, ""))
    return out


def report(folder):
    for device, prefix, clocks in (("cuda", "async_cuda_", ("capture", "pressure")),
                                   ("cpu", "async_", ("capture", "pressure", "slow"))):
        frames, queries = load(folder, prefix, clocks)
        for clock in clocks:
            for room in ("all", *ROOMS):
                for arm in ARMS:
                    yield summarize(device, clock, room, arm, frames, queries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = list(report(ROOT/"results/s8"))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
