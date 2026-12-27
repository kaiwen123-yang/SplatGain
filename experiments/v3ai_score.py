"""Post-seal evaluation of actual anisotropic fields at fixed X1 poses."""
from collections import Counter
import json
import sys
import cv2
import numpy as np
import torch

from experiments.v3ai_corridor import (ARMS, COR, BASE, ROOT, OUT, RUN, source, read, publish, digest,
                                        validate)
from experiments.v3aa_views import refs, CameraMap, measurement, support, compare, ssim, metric, fill, summary
from experiments.v3af_reference import context, counts, report
from experiments.v3ac_score import transitions


@torch.inference_mode()
def score(n):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.055)
    meta, main, clock, K, X, order = refs(n)
    folder = ROOT/str(n)
    raw = COR/"indoor_check_1219/reference"
    bg = COR/f"limit/{n}/maps/background.npz"
    prior = BASE/f"locals/{n}/limit_full"
    seal, = read(prior/"native_seal.csv")
    assert seal["table"] == digest(prior/"native.csv") and seal["background"] == digest(bg)
    expected = read(prior/"native.csv")
    net = metric()
    readers = {}
    for r in read(folder/"receipts.csv"):
        name = r["arm"]
        target = source(n) if name == "none" else folder/name/"field.npz"
        assert digest(target) == r["field"]
        assert meta["poses"] == r["cameras"] and meta["inputs"] == r["inputs"]
        readers[name] = CameraMap(target, bg, K, groups=meta["anchors"])
    assert tuple(readers) == ARMS
    records = {name: [] for name in ARMS}
    pending = {name: [] for name in ARMS}
    missing = 0
    for j, i in enumerate(order):
        reference = measurement(raw/str(i), (480, 640, 3), "u1")
        d = measurement(raw/f"{i}.depth", (480, 640), "<u2")
        m, gt = support(d), d.astype("d")*.001
        ctx = context(gt)
        located = np.isfinite(X[i]).all()
        if not located:
            missing += 1
        assert int(expected[j]["index"]) == int(clock[j]["index"]) == i
        for name in ARMS:
            if located:
                rgb, z = readers[name](X[i])
            else:
                rgb, z = np.zeros_like(reference), np.zeros_like(gt)
            if name == "none":
                base = z[m[0]]
            record = counts(gt, z, ctx, relaxed=False)
            geo = compare(m, z, z)[0]["sg"]
            assert record["valid"] == geo["valid"] == int(clock[j]["valid"])
            assert record["ok10"] == geo["ok10"]
            delta = transitions(base, z[m[0]], m[1])
            sse = int(np.square(reference.astype("i4")-rgb).sum(dtype="i8"))
            if name == "none":
                assert int(expected[j]["sse"]) == sse and int(expected[j]["ok10"]) == geo["ok10"]
            area = {k: v for k, v in record.items() if k.startswith("r")}
            row = dict(**geo, **area, **delta, sse=sse, channels=reference.size,
                       ssim=ssim(reference.astype("f")/255., rgb.astype("f")/255.))
            records[name].append(row)
            pending[name].append((reference, rgb))
            if len(pending[name]) == 6:
                fill(net, pending[name], records[name])
        if (j+1) % 50 == 0:
            print(n, j+1, len(order), flush=True)
    assert missing == int(main["missing"])
    for name in ARMS:
        if pending[name]:
            fill(net, pending[name], records[name])
        assert all("lpips" in row for row in records[name])
    temp = folder/"private.part"
    temp.write_text(json.dumps(dict(missing=missing, rows=records), allow_nan=False))
    temp.replace(folder/"private.json")
    print("scored", n, len(order), missing, flush=True)


def value(rows):
    agg = Counter()
    for r in rows:
        agg.update(r)
    agg["front"], agg["missing"] = agg["close"], agg["miss"]
    updated = report(agg)
    record = summary(rows)
    assert abs(updated["ok10_pct"]-record["ok10_pct"]) < 1.e-8
    assert agg["net"] == agg["gained"]-agg["harmed"]
    return dict(**record, **{k: v for k, v in updated.items() if k.startswith("r")},
                **{k: agg[k] for k in ("gained", "harmed", "net", "repaired_front", "lost_front",
                                       "newly_missing", "newly_seen", "new_front")})


def collect():
    validate()
    details, totals, absent = [], {name: [] for name in ARMS}, 0
    for n in (1, 2, 3):
        data = json.loads((ROOT/f"{n}/private.json").read_text())
        absent += data["missing"]
        for arm in ARMS:
            rows = data["rows"][arm]
            totals[arm].extend(rows)
            details.append(dict(fold=n, arm=arm, absent=data["missing"], **value(rows)))
    result = [dict(arm=a, absent=absent, **value(totals[a])) for a in ARMS]
    assert all((r["views"], r["absent"], r["valid"]) == (1158, 6, 182225898) for r in result)
    for r in result:
        assert r["net"] == sum(x["net"] for x in details if x["arm"] == r["arm"])
    prior, = [r for r in read(RUN/"results/v3af/corridor.csv") if r["arm"] == "limit_full"]
    for k in ("ok10_pct", "r3_ok10_pct", "r7_three_shape_pct"):
        assert abs(float(prior[k])-result[0][k]) < 1.e-8
    publish(OUT, "folds", details)
    publish(OUT, "corridor", result)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "collect":
        collect()
    else:
        score(int(sys.argv[1]))
