"""Merge disjoint S8 delivery runs and summarize every input, including overwritten work."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.s8_async import save


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows, queries, keys):
    complete = [r for r in rows if r["output"] == "complete"]
    good = [r for r in rows if r["preview"]]
    starts = [r for r in rows if int(r["frame"]) == 1]
    result = dict(zip(("room", "clock", "arm"), keys, strict=True))
    result.update(runs=len(starts), inputs=len(rows), tracked=len(good), lost=len(rows)-len(good),
                  complete=len(complete), replaced=sum(r["output"] == "replaced" for r in rows),
                  old_on_return=sum(int(r["superseded"]) for r in complete),
                  read_refined=sum(int(r["refined"]) for r in complete),
                  backlog=sum(int(r["backlog"]) > 0 for r in rows),
                  max_backlog=max(int(r["backlog"]) for r in rows))
    for status in ("committed", "expired", "busy"):
        result[status] = sum(r["edit"] == status for r in rows)
    result["next_verified"] = sum(r["carried"] == "1" for r in rows)
    result["retired"] = sum(int(r["retired"] or 0) for r in rows)
    for budget in (100, 150, 500):
        for col in ("preview", "enqueue", "read", "render"):
            result[f"{col}{budget}"] = sum(
                bool(r[col]) and int(r[col])-int(r["rgb"]) <= budget*10**6 for r in rows)
    intervals = (("pair_wait", "pair", "rgb"), ("input_wait", "decode", "pair"),
                 ("decode", "decoded", "decode"), ("push", "end_push", "start_push"),
                 ("publish", "preview", "end_push"), ("map", "preview", "rgb"),
                 ("edit", "end_edit", "start_edit"), ("ready", "commit", "rgb"),
                 ("queue", "read", "enqueue"), ("raster", "render", "read"),
                 ("image", "render", "rgb"))
    for name, end, start in intervals:
        times = [(int(r[end])-int(r[start]))/1e6 for r in rows if r[end] and r[start]]
        for p in (50, 95):
            result[f"{name}_p{p}_ms"] = round(float(np.percentile(times, p)), 4) if times else ""
    first = [(int(r["render"])-int(r["rgb"]))/1e6 for r in starts if r["render"]]
    result["first_delivered"] = len(first)
    result["first_image_max_ms"] = round(max(first), 4) if first else ""
    for stage in ("prefix", "deadline"):
        subset = [r for r in queries if r["readout"] == stage]
        result[stage+"_n"] = len(subset)
        result[stage+"_late"] = sum(r["expected"] != r["latest"] for r in subset)
        result[stage+"_empty"] = sum(r["version"] == "empty" for r in subset)
        result[stage+"_valid"] = sum(int(r["valid"]) for r in subset)
        for cm in ("10", "5"):
            result[stage+"_correct"+cm] = sum(int(r["correct"+cm]) for r in subset)
    return result


def summary(frames, queries):
    groups = {(r["room"], r["clock"], r["arm"]) for r in frames}
    groups.update({("all", c, a) for _, c, a in groups})
    for room, clock, arm in sorted(groups):
        def subset(rows):
            return [r for r in rows if (room == "all" or r["room"] == room)
                    and r["clock"] == clock and r["arm"] == arm]
        yield summarize(subset(frames), subset(queries), (room, clock, arm))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--merge", action="store_true", help="also save combined frame, query and input receipts")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    prefix = "async_cuda_" if a.device == "cuda" else "async_"
    tables = {k: [r for d in a.sources for r in read(d/f"{prefix}{k}.csv")]
              for k in ("frames", "queries", "inputs")}
    runs = [(r["room"], r["clock"], r["arm"], r["order"]) for r in tables["inputs"]]
    if len(set(runs)) != len(runs):
        raise ValueError("duplicate run")
    tables["summary"] = list(summary(tables["frames"], tables["queries"]))
    a.output.mkdir(exist_ok=True, parents=True)
    for k, rows in tables.items():
        if k == "summary" or a.merge:
            save(a.output/f"{prefix}{k}.csv", rows)


if __name__ == "__main__":
    main()
