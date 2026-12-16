"""Paired online controls: seal sensor/anchor status, split key/ordinary timings."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from experiments.s9_report import read, save
from experiments.v3_track import rectangular
from experiments.v3b_track_report import collect


def timing(source, scene, arms):
    for arm in arms:
        path = source/scene/arm
        rows = read(path/"events.csv")
        for split in ("ordinary", "key", "all"):
            subset = [r for r in rows if split == "all" or bool(int(r["keyframe"])) == (split == "key")]
            for key in ("dt_ms", "decode_ms", "sensor_ms"):
                if key not in rows[0]:
                    continue
                values = np.array([float(r[key]) for r in subset])
                if not np.isfinite(values).all() or min(values) <= 0:
                    raise ValueError("invalid duration")
                yield dict(scene=scene, arm=arm, split=split, clock=key, attempted=len(values),
                           accepted=sum(int(r["accepted"]) for r in subset),
                           mean_ms=values.mean(), p50_ms=np.percentile(values, 50),
                           p95_ms=np.percentile(values, 95), p99_ms=np.percentile(values, 99),
                           full_retries=sum(r["local"] == "full_retry" for r in subset))


def run(root, source, stage1, scenes, arms, output):
    data = collect(root, source, stage1, scenes, arms)
    clocks = [r for scene in scenes for r in timing(source, scene, arms)]
    output.mkdir(exist_ok=False, parents=True)
    for key, rows in data.items():
        if key in ("events", "changes", "failures", "loops"):
            # The control arm's full receipts are in first/. Avoid duplicating them.
            rows = [r for r in rows if r["arm"] in arms and r["arm"] != "full"]
        if rows:
            save(output/(key+".csv"), rectangular(rows))
    save(output/"clocks.csv", clocks)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--stage1", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.source, args.stage1, args.scenes, args.arms, args.output)
