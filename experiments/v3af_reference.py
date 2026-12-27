"""Metric calibration on held-out depths. Never imported by mapping or fitting code."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import mean
import sys

import cv2
import numpy as np

from experiments.v3h_stream_report import read, publish
from splatgain.v3.tum import K, pairs, poses, role, verify_track
from splatgain.v3z_edges import evaluate, rates, support
from splatgain.v3af_shape import paired, scaled, triples, warp

BASE = Path(os.environ["BASE"])
RUN = Path(os.environ["SG_RUN"])
DEV = ("1_desk", "1_desk2", "1_xyz", "1_room")
ROOT = RUN / "resolution"
OUT = RUN / "results/v3af"


def context(depth):
    return support(depth), {r: triples(depth, r) for r in (3, 7)}


def counts(gt, z, ctx, *, relaxed=True):
    masks, indices = ctx
    record = evaluate(gt, z, masks)
    for r, triples_r in indices.items():
        values = paired(triples_r, z, relaxed=relaxed)
        assert values["centers"] == record[f"r{r}_ridge"]
        assert values["center"] + values["center_outside"] == record[f"r{r}_ok10"]
        record.update({f"r{r}_{k}": v for k, v in values.items()})
    return record


def report(agg):
    summary = rates(agg)
    for r in (3, 7):
        stem = f"r{r}_"
        n = agg[stem+"centers"]
        for k in ("both_background", "three_depth", "three_shape", "three_shift2", "center_only"):
            if stem+k in agg:
                summary[stem+k+"_pct"] = (100*agg[stem+k]/n if n else "")
    return summary


def macro(rows):
    data = []
    for a in sorted(set(row["arm"] for row in rows)):
        g = [r for r in rows if r["arm"] == a]
        assert len(g) == 4 and {r["scene"] for r in g} == set(DEV)
        result = dict(arm=a, views=sum(int(r["views"]) for r in g),
                      valid=sum(int(r["valid"]) for r in g))
        for key in g[0]:
            if key.endswith("_pct"):
                assert all(r[key] != "" for r in g)
                result[key] = mean(float(r[key]) for r in g)
            elif key.endswith("count"):
                result[key] = sum(int(r[key]) for r in g)
        data.append(result)
    return data


def reference(s):
    assert s in DEV
    folder = BASE/f"smooth/data/rgbd_dataset_freiburg{s}"
    stream, _ = pairs(folder)
    trajectory = poses(folder, [t for t, _, _ in stream])
    available = verify_track(stream, read(BASE/f"smooth/tracks/{s}.csv"))
    queries = [i for i in range(len(stream)) if role(i, 40) == "query"]
    group = defaultdict(Counter)
    flags = Counter()

    def depth(k):
        filename = json.loads(stream[k][2])["depth"]
        z = cv2.imread(str(folder/filename), -1)
        assert z.shape == (480, 640) and z.dtype == np.uint16
        return (z.astype("f")/5000.).astype("d")

    for i in queries:
        t = stream[i][0]
        assert t in trajectory
        gt = depth(i)
        ctx = context(gt)
        raw = dict(identity=gt, half=scaled(gt, 2, 1), quarter=scaled(gt, 4, 1))
        for shift in (1, 2):
            z = np.zeros_like(gt)
            z[:, shift:] = gt[:, :-shift]
            raw[f"shift{shift}"] = z
        for key, delta in (("previous", -7), ("following", 1)):
            # Reproject actual nearby scheduled sensor observations with reference poses.
            # Missing trajectory, failed writes and holes stay in the denominator.
            k = i+delta
            if k < len(stream) and k in available and stream[k][0] in trajectory:
                assert k % 8 == 0 and role(k, 40) == "sensor"
                relative = np.linalg.solve(trajectory[t], trajectory[stream[k][0]])
                raw[key] = warp(depth(k), relative, K)
            else:
                raw[key] = np.zeros_like(gt)
                flags[key] += 1
        for key, z in raw.items():
            group[key].update(counts(gt, z, ctx))
    control, = read(BASE/f"smooth/scores/{s}/go_0/summary.csv")
    records = []
    for name, agg in group.items():
        assert agg["valid"] == int(control["valid"])
        records.append(dict(scene=s, arm=name, views=len(queries), absent=flags[name],
                            **report(agg)))
    assert records[0]["r3_three_shape_pct"] == 100.
    d = ROOT/s
    d.mkdir(parents=True, exist_ok=True)
    publish(d, "reference", records)
    print(s, len(queries), [r["r3_count"] for r in records],
          [round(r["r3_three_shape_pct"], 3) for r in records], flush=True)


def collect():
    rows = [r for s in DEV for r in read(ROOT/s/"reference.csv")]
    assert len(rows) == 28
    result = macro(rows)
    assert all(r["views"] == 81 and r["valid"] == 18773723 for r in result)
    OUT.mkdir(exist_ok=True, parents=True)
    publish(OUT, "reference", rows)
    publish(OUT, "reference_mean", result)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    collect() if sys.argv[1] == "collect" else reference(sys.argv[1])
