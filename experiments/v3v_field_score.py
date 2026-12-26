"""Independent common readout of late-pose interventions. Only aggregates are public."""
import json
from pathlib import Path
import sys
from statistics import mean

import cv2
import torch
import gsplat
import numpy as np

from experiments.v3r_views import (fingerprint, CameraMap, digest, verify, queries, read,
                                   fill, metric, summary, publish)
from experiments.v3e_measure import read as measurement
from experiments.v3e_paired import compare, support
from experiments.v3v_fields import C, FIELDS, NAMES
from splatgain.v3.metrics import ssim

PUB = Path(__file__).resolve().parents[1] / "results/v3v"


def refs(n):
    root = C / f"paths/{n}"
    meta, _ = verify(root)
    K = np.load(root / "K.npy")
    V = np.load(root / "queries.npy")
    ids = list(queries(n))
    origin = C / f"score/{n}/P1/ddd/X1"
    main, = read(origin / "summary.csv")
    assert main["K"] == digest(root / "K.npy") and main["cameras"] == fingerprint(V)
    assert main["gsplat"] == gsplat.__version__ and main["inputs"] == meta["inputs"]
    assert main["track"] == meta["poses"]
    clock = read(origin / "scores.csv")
    assert [int(r["index"]) for r in clock] == ids
    return meta, main, clock, K, V, ids


@torch.inference_mode()
def score(n, names=NAMES, folder=FIELDS):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    meta, main, clock, K, poses, ids = refs(n)
    gt = C / "indoor_check_1219/reference"
    net = metric()
    for a in names:
        d = folder / str(n) / a
        tag = json.loads((d / "done.json").read_text())
        assert tag["inputs"] == main["inputs"] and tag["poses"] == main["track"]
        assert tag["version"] == a and tag["fold"] == n
        limited = a.startswith("limit_")
        reference = C / ("limit" if limited else "maps") / str(n) / "maps"
        if limited:
            ctrl = json.loads((reference / "limit_ddd/done.json").read_text())
            assert ctrl["ids"] == tag["ids"]
        bg = reference / "background.npz"
        model = d / "field.npz"
        out = d / "scores"
        out.mkdir(exist_ok=True)
        key = digest(model)
        if (out / "summary.csv").is_file():
            hdr, = read(out / "summary.csv")
            assert hdr["model"] == key and hdr["cameras"] == main["cameras"]
            assert hdr["grid"] == digest(out / "grid.npz") and hdr["readout"] == digest(out / "scores.csv")
            continue
        cam = CameraMap(model, bg, K, groups=meta["anchors"])
        with np.load(C / f"paths/{n}/track.npz") as z:
            assert np.array_equal(cam.poses, z["poses"][1::3])
        count = len(cam.p[0]) + len(cam.b[0])
        if limited:
            assert count <= 1250000
        heat, rows, missing = [], [], 0

        def blocks(x):
            return x.reshape(15,32,20,32).sum((1,3)).astype("u2")

        for j in range(0, len(ids), 8):
            batch = []
            for i in ids[j:j+8]:
                if np.isfinite(poses[i]).all():
                    rgb, z = cam(poses[i])
                else:
                    rgb, z = np.zeros((480,640,3),"u1"), np.zeros((480,640),"f")
                    missing += 1
                frame = measurement(gt/str(i),(480,640,3),"u1")
                depth = measurement(gt/f"{i}.depth",(480,640),"<u2")
                ctx = support(depth)
                part = compare(ctx,z,z)[0]["sg"]
                assert int(clock[len(rows)]["valid"]) == part["valid"] and np.isfinite(z).all()
                good = ctx[0] & (z>0) & (abs(z-depth*.001)<=.1)
                assert good.sum() == part["ok10"]
                rows.append(dict(index=i, **part, channels=rgb.size,
                                 sse=int(np.square(frame.astype("i4")-rgb).sum(dtype="i8")),
                                 ssim=ssim(frame.astype("f")/255.,rgb.astype("f")/255.)))
                heat.append(np.stack([blocks(ctx[0]),blocks(good)]))
                batch.append((frame,rgb))
            fill(net,batch,rows)
        assert missing == int(main["missing"]) and len(rows) == len(ids)
        np.savez_compressed(out / "grid.npz", ids=ids, cells=heat)
        publish(out, "scores", rows)
        header = dict(fold=n, arm=a, model=key, cameras=main["cameras"], points=count, missing=missing,
                      inputs=main["inputs"], track=main["track"], refolded=tag["refolded"],
                      extra=tag["projected_extra"], map_bytes=model.stat().st_size+bg.stat().st_size,
                      grid=digest(out/"grid.npz"), readout=digest(out/"scores.csv"), **summary(rows))
        publish(out, "summary", [header])
        print(n, a, header["ok10_pct"], header["edge10_pct"], header["psnr"], flush=True)
        del cam


def collect(names=NAMES, folder=FIELDS, key="field"):
    receipts, results = [], []
    for a in names:
        all_rows, counts, missing = [], [], 0
        for n in (1,2,3):
            out = folder / str(n) / a / "scores"
            hdr, = read(out / "summary.csv")
            main, = read(C / f"score/{n}/P1/ddd/X1/summary.csv")
            assert all(hdr[k] == main[k] for k in ("inputs","track","cameras","valid","views","missing"))
            assert hdr["model"] == digest(out.parent / "field.npz") and hdr["readout"] == digest(out / "scores.csv")
            data = [{k: float(v) for k,v in r.items()} for r in read(out / "scores.csv")]
            assert list(queries(n)) == [int(r["index"]) for r in data]
            assert abs(summary(data)["ok10_pct"]-float(hdr["ok10_pct"])) < 1.e-7
            receipts.append({k:hdr[k] for k in ("fold","arm","model","inputs","track","cameras",
                                                "points","map_bytes","views","missing","refolded","extra","readout")})
            counts.append(int(hdr["points"]))
            missing += int(hdr["missing"])
            results.append(dict(fold=n,arm=a,points=counts[-1],missing=int(hdr["missing"]),**summary(data)))
            all_rows.extend(data)
        assert len(all_rows) == 1158 and missing == 6 and sum(r["valid"] for r in all_rows) == 182225898
        results.append(dict(fold=0,arm=a,points=mean(counts),missing=missing,**summary(all_rows)))
        print(a, results[-1]["ok10_pct"], results[-1]["psnr"])
    publish(PUB, key+"_receipts", receipts)
    publish(PUB, key+"_quality", results)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        score(int(sys.argv[1]))
