"""Replay actual sealed maps against three-sample profiles, without using them to fit."""
from collections import Counter
from pathlib import Path
import json
import os
import sys

import cv2
import numpy as np
import torch

from experiments.v3af_reference import BASE, RUN, DEV, ROOT, OUT, context, counts, report, macro
from experiments.v3h_render import scene, digest
from experiments.v3h_stream_report import read, publish
from experiments.v3l_score import query_list, render
from experiments.v3w_quality import planes
from splatgain.v3x_compact import unpack


def fields(s):
    for label in ("go", "native4once", "native3"):
        d = RUN/f"retain/r0/{s}/{label}"
        info = json.loads((d/"clock.json").read_text())
        if label == "go":
            path, = (d/"goRun/gs/merged").glob("*/point_cloud.ply")
        else:
            path = d/"field.sg16"
        yield label, path, info["map_id"], read(d/("per_view.csv" if label == "go" else "views.csv"))
    for arm in ("base", "all", "joint", "sequential"):
        d = BASE/f"source/analytic/{s}/{arm}"
        receipt, = read(d/"receipt.csv")
        yield "ae_"+arm, d/"field.sg16", receipt["map_id"], read(d/"views.csv")


@torch.inference_mode()
def tum(s):
    assert s in DEV
    os.chdir(BASE/"smooth")
    samples = [(i, q, context(q.depth.astype("d"))) for i, q in query_list(s) if q.pose is not None]
    scores = []
    for arm, src, sha, records in fields(s):
        assert sha == digest(src)
        field = scene(src) if src.suffix == ".ply" else planes(torch.from_numpy(unpack(src.read_bytes())).cuda())
        tally = Counter()
        for (i, q, ctx), r in zip(samples, records, strict=True):
            _, z = render(field, q)
            row = counts(q.depth.astype("d"), z, ctx)
            assert i == int(r["index"]) and row["ok10"] == int(r["ok10"])
            assert row["valid"] == int(r["valid"])
            tally.update(row)
        scores.append(dict(scene=s, arm=arm, views=len(records), sha=sha, **report(tally)))
        print(s, arm, scores[-1]["r3_three_shape_pct"], scores[-1]["r7_three_shape_pct"], flush=True)
    publish(ROOT/s, "maps", scores)


@torch.inference_mode()
def private(n):
    # The dense-pose tests changed the readout. This replay fixes all X1 cameras.
    from experiments.v3aa_views import refs, readers, COR, measurement
    meta, main, clock, K, X, order = refs(n)
    bank = readers(n, meta, K)
    reference = COR/"indoor_check_1219/reference"
    aggregates = {name: Counter() for name in bank}
    missing = 0
    for j, i in enumerate(order):
        truth = measurement(reference/f"{i}.depth", (480, 640), "<u2").astype("d")*.001
        ctx = context(truth)
        if not np.isfinite(X[i]).all():
            missing += 1
        for arm, (reader, records, _) in bank.items():
            pred = reader(X[i])[1] if np.isfinite(X[i]).all() else np.zeros_like(truth)
            row = counts(truth, pred, ctx, relaxed=False)
            assert i == int(records[j]["index"]) and row["ok10"] == int(float(records[j]["ok10"]))
            assert row["valid"] == int(clock[j]["valid"])
            aggregates[arm].update(row)
        if (j+1) % 100 == 0:
            print(n, j+1, len(order), flush=True)
    assert missing == int(main["missing"])
    folder = ROOT/f"fold{n}"
    folder.mkdir(exist_ok=True, parents=True)
    rows = [dict(fold=n, arm=name, views=len(order), absent=missing, **values)
            for name, values in aggregates.items()]
    publish(folder, "counts", rows)
    print("validated", n, len(order), missing, flush=True)


def collect():
    rows = [r for s in DEV for r in read(ROOT/s/"maps.csv")]
    result = macro(rows)
    assert len(result) == 7 and all(r["views"] == 81 and r["valid"] == 18773723 for r in result)
    before = json.loads((Path(__file__).resolve().parents[1]/"results/v3af/before.json").read_text())
    for r in result:
        if r["arm"].startswith("ae_"):
            q = before["silhouette"][r["arm"][3:]]
            for key in ("ok10_pct", "r3_paired_f1_pct", "r7_paired_f1_pct", "r3_side_false_pct"):
                assert abs(q[key] - r[key]) < 1.e-8
    publish(OUT, "maps", rows)
    publish(OUT, "maps_mean", result)
    all_rows = [r for n in (1, 2, 3) for r in read(ROOT/f"fold{n}/counts.csv")]
    assert len(all_rows) == 15
    summaries = []
    for arm in sorted(set(r["arm"] for r in all_rows)):
        group = [r for r in all_rows if r["arm"] == arm]
        assert sorted(r["fold"] for r in group) == ["1", "2", "3"]
        agg = Counter()
        for row in group:
            agg.update({k: int(v) for k, v in row.items() if k not in ("arm", "fold")})
        assert (agg["views"], agg["absent"], agg["valid"]) == (1158, 6, 182225898)
        summaries.append(dict(arm=arm, views=agg["views"], absent=agg["absent"], **report(agg)))
    publish(OUT, "corridor", summaries)
    publish(OUT, "corridor_counts", all_rows)


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    arg = sys.argv[1]
    if arg in DEV:
        tum(arg)
    elif arg in ("1", "2", "3"):
        private(int(arg))
    else:
        assert arg == "collect"
        collect()
