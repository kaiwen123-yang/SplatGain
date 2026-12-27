"""Eight time cuts with subsequent cameras and true synthetic state changes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from experiments.v3al_motion import (ROOT, OUT, ARM, TRIALS, CATEGORIES, PERIODS, REAL, PANEL, MODES,
                                    geometry, simulated_pose, read, publish, digest, unpack, panel)
from experiments.eth_next import scope
from experiments.eth_data import Video, queries
from experiments.eth_maps import draw, planes, measured, compare, ssim, fill, metric, summary
from experiments.v3af_reference import counts, context, report
from experiments.v3ac_score import transitions


def synthetic_queries(label):
    change = label.split("_")[0]
    K = np.array([[525.,0.,319.5], [0.,525.,239.5], [0.,0.,1.]])
    for i in range(8):
        T = simulated_pose((i+.37)/8.)
        c, z, surface = geometry(change, True, T, target=True)
        _, prior, old = geometry(change, False, T, target=True)
        regions = {"vacated": old == 3, "introduced": surface == 4, "thin": surface >= 5,
                   "background": (surface == old) & (surface <= 2)}
        assert not np.any(regions["vacated"] & regions["introduced"])
        yield i, (T, c, np.rint(z*5000.).astype("u2"), K, regions, prior)


def real_queries(video, label):
    mode = label.split("_")[0]
    end = int(read(ROOT/label/"inputs.csv")[-1]["last"])
    ids = list(range(end+4, end+4+8*8, 8))
    assert set(ids) <= set(video.queries)
    # Construct the same anchored target cameras as eth_data.queries, without
    # reading any past or later query outside the eight selected positions.
    reference = video.truth()
    if mode == "known":
        anchor = np.linalg.inv(reference[next(i for i in video.writes if i in reference)])
    else:
        from experiments.eth_data import track
        records, _ = track(video, mode)
        j = next(i for i in records if i in reference)
        anchor = records[j]@np.linalg.inv(reference[j])
    for i in ids:
        if i not in reference:
            yield i, None
        else:
            c, z = video.read(i, held=True)
            yield i, (anchor@reference[i], c, z, video.K, {}, None)


def detail(mask, z, d, old):
    values = {}
    for name, area in mask.items():
        vl = area & (z > 0.)
        values[name+"_n"] = int(area.sum())
        values[name+"_ok"] = int((vl & (np.abs(z-d) <= .10)).sum())
        values[name+"_miss"] = int((area & (z == 0.)).sum())
        values[name+"_near"] = int((vl & (z < d-.10)).sum())
        if name == "vacated":
            values["ghost"] = int((vl & (np.abs(z-old) <= .10)).sum())
    return values


@torch.inference_mode()
def evaluate(label, streams):
    frames = []
    key = sha256()
    for i, content in streams:
        if content is None:
            continue
        T, c, z, K, regions, old = content
        gt = z.astype("d")/5000.
        key.update(np.int64(i).tobytes()+z.tobytes()+c.tobytes()+T.tobytes())
        frames.append((i, T, c, z, K, regions, old, context(gt), measured(z)))
    d = ROOT/label
    if not frames:
        (d/"empty").write_text("no reference in eight planned query slots\n")
        print("unavailable", label, flush=True)
        return
    original = {}
    net = metric()
    inventory = read(d/"maps.csv")
    assert [q["arm"] for q in inventory] == list(ARM)
    for r in inventory:
        name = r["arm"]
        source = d/(name+".sg16")
        assert r["sha"] == digest(source)
        g = planes(torch.from_numpy(unpack(source.read_bytes())).cuda())
        rows, batch = [], []
        for i, T, c, z, K, regions, old, ctx, geom in frames:
            rgb, prediction = draw(g, T, K, z.shape)
            gt = z.astype("d")/5000.
            levels = compare(geom, prediction, prediction)[0]["sg"]
            support = counts(gt, prediction, ctx, relaxed=False)
            assert levels["ok10"] == support["ok10"]
            p = prediction[geom[0]]
            if name == "old":
                original[i] = p.copy()
            before = original[i]
            delta = transitions(before, p, geom[1])
            old_front = (before > 0.) & (before < geom[1]-.10)
            old_gap = (before == 0.) | (before > geom[1]+.10)
            good = (p > 0.) & (np.abs(p-geom[1]) <= .10)
            stable = (before > 0.) & (np.abs(before-geom[1]) <= .10)
            assert np.all(old_front | old_gap | stable)
            values = dict(index=i, **levels, **delta, **detail(regions, prediction, gt, old),
                          original_front=int(old_front.sum()), retained_front=int(
                              (old_front & (p>0.) & (p<geom[1]-.10)).sum()),
                          original_gap=int(old_gap.sum()), filled_gap=int((old_gap & good).sum()),
                          originally_stable=int(stable.sum()),
                          **{k: v for k, v in support.items() if k.startswith("r")},
                          channels=c.size, sse=int(np.square(rgb.astype("i4")-c).sum(dtype="i8")),
                          ssim=ssim(c.astype("f")/255., rgb.astype("f")/255.))
            assert values["gained"] == values["filled_gap"] + values["repaired_front"]
            rows.append(values)
            batch.append((c, rgb))
            if len(batch) == 4:
                fill(net, batch, rows)
        if batch:
            fill(net, batch, rows)
        publish(d, name+"_views", rows)
    publish(d, "readback", [dict(test=label, arm=a, queries=key.hexdigest(),
            planned=8, valid_views=len(frames), table=digest(d/f"{a}_views.csv")) for a in ARM])
    print("read", label, len(frames), len(ARM), flush=True)


def collapse(items):
    acc = Counter()
    for row in items:
        acc.update(row)
    acc["front"], acc["missing"] = acc["close"], acc["miss"]
    z = summary(items)
    z.update({k: v for k, v in report(acc).items() if k.startswith("r")})
    def ratio(a, b):
        return 100.*acc[a]/acc[b] if acc[b] else ""
    for k in ("gained", "harmed", "net", "lost_front", "original_front", "original_gap",
              "originally_stable", "retained_front", "repaired_front", "filled_gap"):
        z[k] = acc[k]
    z.update(front_persistence=ratio("retained_front", "original_front"),
             front_repaired=ratio("repaired_front", "original_front"),
             gap_repaired=ratio("filled_gap", "original_gap"),
             stable_damaged=ratio("harmed", "originally_stable"))
    for key in ("vacated", "introduced", "thin", "background"):
        z[key+"_n"] = acc[key+"_n"]
        for k in ("ok", "miss", "near"):
            z[key+"_"+k+"_pct"] = ratio(key+"_"+k, key+"_n")
    z["ghost_pct"] = ratio("ghost", "vacated_n")
    return z


def collect():
    panel()
    all_rows, by_case, seals = {}, [], []
    absent = []
    for label in PANEL:
        d = ROOT/label
        if (d/"empty").is_file():
            absent.append(label)
            continue
        cert = read(d/"readback.csv")
        assert [q["arm"] for q in cert] == list(ARM)
        assert len({r["queries"] for r in cert}) == 1
        for q in cert:
            a = q["arm"]
            p = d/f"{a}_views.csv"
            assert digest(p) == q["table"]
            rows = [{k: float(v) if k in ("ssim","lpips") or k.endswith("_m") else int(v)
                    for k,v in r.items()} for r in read(p)]
            assert len(rows) == int(q["valid_views"])
            all_rows[label, a] = rows
            by_case.append(dict(test=label, arm=a, **collapse(rows)))
        seals.extend(cert)
    for end in PERIODS:
        left, right = (f"{mode}_{end}" for mode in MODES)
        assert (left in absent) == (right in absent)
        if left not in absent:
            assert [(q["index"], q["valid"]) for q in all_rows[left, "old"]] == [
                (q["index"], q["valid"]) for q in all_rows[right, "old"]]
    results = []
    for name, labels in [(mode, [f"{mode}_{p}" for p in PERIODS]) for mode in MODES]+[
            (f"simulation_{j}", [f"{x}_{j}" for x in CATEGORIES]) for j in (0, 1)]:
        for a in ARM:
            group = [row for l in labels if l not in absent for row in all_rows[l, a]]
            r = collapse(group)
            results.append(dict(source=name, arm=a, missing=8*len(labels)-len(group), **r))
    publish(OUT, "summary", results)
    publish(OUT, "cases", by_case)
    publish(OUT, "readback", seals)
    print("cases without reference", absent, "readouts", sum(len(r) for r in all_rows.values()), flush=True)


if __name__ == "__main__":
    assert __debug__
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    task = sys.argv[1]
    if task == "collect":
        collect()
    elif task in TRIALS:
        evaluate(task, synthetic_queries(task))
    else:
        assert task in PANEL
        with scope():
            stream = Video(REAL)
            try:
                evaluate(task, real_queries(stream, task))
            finally:
                stream.close()
