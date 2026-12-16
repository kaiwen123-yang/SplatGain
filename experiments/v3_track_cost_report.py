"""Aggregate SIFT graph tail work and common-renderer final map errors."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track import rectangular
from experiments.v3_track_graph_report import matched_queries


def collect(source, scenes):
    tables = defaultdict(list)
    for scene in scenes:
        folder = source/scene/"timed"
        values, = read(folder/"cost.csv")
        timing = read(folder/"timing.csv")
        extra = np.array([sum(float(row[k]) for k in ("decode_s", "descriptor_s", "retrieval_s", "verify_s"))
                          for row in timing])
        replay = np.array([float(row["C7D_s"]) for row in timing])
        if (len(timing) != int(values["anchors"]) or
                not np.isclose(sum(extra)+sum(replay)+float(values["solve_s"]), float(values["tail_s"]))):
            raise ValueError("tail receipt mismatch")
        for key, data in (("build", extra), ("replay", replay)):
            for percentile in (50, 95, 99):
                values[f"{key}_p{percentile}_ms"] = 1000*np.percentile(data, percentile)
        views = read(folder/"views.csv")
        frames = read(folder/"frames.csv")
        paths = read(folder/"drift.csv")
        if len({(x["origin"], x["last"], x["matched"]) for x in paths}) != 1:
            raise ValueError("pose support mismatch")
        summary = read(folder/"summary.csv")
        previous = None
        for r in summary:
            block = [v for v in views if v["arm"] == r["arm"] and v["renderer"] == r["renderer"]]
            if previous is not None:
                matched_queries(previous, block)
            previous = block
            r["cumulative_depth_m"] = sum(float(v["abs_depth_m"]) for v in block)
            r["hit"] = sum(int(v["hit"]) for v in block)
            r["sse_rgb"] = sum(float(v["sse"]) for v in block)
            if not np.isclose(r["cumulative_depth_m"]/r["hit"], float(r["l1_hit_m"])):
                raise ValueError("depth denominator mismatch")
        for key, rows in (("cost", [values]), ("timing", timing), ("poses", paths),
                          ("frames", frames), ("maps", summary), ("views", views)):
            tables[key].extend(dict(scene=scene, **row) for row in rows)
        for key in ("links", "missing"):
            if (folder/(key+".csv")).exists():
                tables[key].extend(dict(scene=scene, **r) for r in read(folder/(key+".csv")))
    return tables


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    tables = collect(a.source, a.scenes)
    a.output.mkdir(exist_ok=False, parents=True)
    for key, data in tables.items():
        save(a.output/(key+".csv"), rectangular(data))
