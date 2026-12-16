"""Seal direct-edge counts, common-support poses and per-query scores."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track import rectangular
from experiments.v3_track_graph_report import matched_queries


def combine(source, scenes):
    results = defaultdict(list)
    for name in scenes:
        out = source/name/"C7D"
        edges = read(out/"links.csv")
        summary, = read(out/"graph.csv")
        if len(edges) != int(summary["attempts"]):
            raise ValueError("wrong attempt count")
        if sum(r["status"] == "accepted" for r in edges) != int(summary["accepted"]):
            raise ValueError("wrong acceptance count")
        scores = read(out/"scores.csv")
        reference = read(out.parent/"C7G"/"scores.csv")
        matched_queries(reference, scores)
        for table, rows in (("links", edges), ("graph", [summary]), ("poses", read(out/"poses.csv")),
                            ("maps", read(out/"summary.csv")), ("views", scores)):
            results[table].extend(dict(scene=name, **r) for r in rows)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = combine(a.source, a.scenes)
    a.output.mkdir(parents=True, exist_ok=False)
    for name, rows in data.items():
        save(a.output/(name+".csv"), rectangular(rows))
