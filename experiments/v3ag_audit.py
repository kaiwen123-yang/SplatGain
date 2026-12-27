"""Recompute paired speed and quality directly from public single-process observations."""
from pathlib import Path
from statistics import mean, median
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[1]/"results/v3ag/clock"
SCENES = ("1_desk", "1_desk2", "1_xyz", "1_room")
ARMS = ("go", "extra_color", "coarse_color")
QUALITY = ("ok2_pct", "ok10_pct", "edge10_pct", "miss_pct", "mae_cm", "psnr", "ssim", "lpips")
SAFETY = ("close_pct", "distant_pct")
LOWER = ("miss_pct", "mae_cm", "lpips", "close_pct", "distant_pct")


def check(mode):
    def read(key):
        with (ROOT/f"{mode}_{key}.csv").open(encoding="utf8") as f:
            return list(csv.DictReader(f))
    logs, scored, poses, reports = map(read, ("times", "scores", "poses", "summary"))
    assert len(logs) == len(scored) == 12*len(ARMS) and len(poses) == 12
    assert all(int(v["clock_exact"]) for v in poses)
    assert all(float(r["max_m"]) < 1.e-6 and float(r["max_rad"]) < 1.e-6 for r in poses)
    assert sum(int(r["rows"]) for r in poses) == (399 if mode == "fixed" else 418)*3
    for i, (x, y) in enumerate(zip(logs, scored, strict=True)):
        assert int(x["order"]) == i and all(y[k] == v for k, v in x.items())
        assert float(x["process_s"])+1.e-8 >= float(x["map_s"])+float(x["track_s"])
        assert (float(x["track_s"]) > 0) == (mode == "raw")
        assert all(math.isfinite(float(y[k])) for k in QUALITY+SAFETY)
    table = {(q["scene"], q["arm"], int(q["rep"])): q for q in scored}
    assert len(table) == 12*len(ARMS)
    stats = {}
    for s in SCENES:
        group = [q for q in scored if q["scene"] == s]
        assert all(len({q[k] for q in group}) == 1 for k in
                   ("camera", "sensor", "track", "writes", "views", "valid"))
        for a in ARMS:
            run = [table[s, a, j] for j in range(3)]
            values = [float(q["process_s"]) for q in run]
            stats[s, a] = {k: mean(float(q[k]) for q in run) for k in QUALITY+SAFETY}
            stats[s, a].update(time=median(values), slow=max(values), fast=min(values))
    def total(a, key):
        return sum(stats[s, a][key] for s in SCENES)
    def time(a, j):
        return sum(float(table[s, a, j]["process_s"]) for s in SCENES)
    answers = {}
    for a in ARMS[1:]:
        tests = {}
        for k in QUALITY+SAFETY:
            direction = -1 if k in LOWER else 1
            parts = {s: direction*(stats[s,a][k]-stats[s,"go"][k]) for s in SCENES}
            omissions = {s: mean(parts[j] for j in SCENES if s != j) for s in SCENES}
            tests[k] = dict(by_scene=parts, mean=mean(parts.values()), wins=sum(v>0. for v in parts.values()),
                            omit_one=omissions, positive_in_all_omissions=min(omissions.values())>0.)
        ratio = total("go", "time")/total(a, "time")
        success = ratio >= 10. and all(tests[k]["mean"] > 0 for k in QUALITY)
        report, = [q for q in reports if q["arm"] == a]
        assert abs(float(report["ratio"])-ratio) < 1.e-9 and bool(int(report["quality_10x"])) == success
        answers[a] = dict(ratio=ratio, rounds=[time("go", j)/time(a, j) for j in range(3)],
                          extremes=total("go", "fast")/total(a, "slow"), tests=tests,
                          mean_pass=success, all_omissions=all(
                              tests[k]["positive_in_all_omissions"] for k in QUALITY))
    return dict(results=answers, processes=len(logs), tables=len(scored),
                observations=sum(int(r["views"]) for r in scored),
                samples_with_cotenants=sum(int(q["concurrent"]) for q in logs))


if __name__ == "__main__":
    assert __debug__
    print(json.dumps({m: check(m) for m in ("fixed", "raw")}, indent=2, allow_nan=False))
