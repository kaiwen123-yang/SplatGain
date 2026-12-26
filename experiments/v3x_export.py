"""Encode, close, reopen and read a compact map using only evaluation cameras."""
from pathlib import Path
from statistics import mean
import os
import sys
import time
import json

import cv2
import numpy as np
import torch
import gsplat
from experiments.v3w_data import BASE, DOMAIN, SCENES, directory, digest, read, publish
from experiments.v3w_quality import metric, planes, measured, compare, ssim, summary, query_list, render, fill
from splatgain.v3x_compact import pack, unpack, normals

OUT = Path(__file__).resolve().parents[1]/"results/v3x"
ROOT = BASE/"delivery"
STRIDES = (2,3,5,8)


def serialize(path,dest):
    with np.load(path) as f:
        g = f["g"]
    start = time.perf_counter()
    raw = pack(g)
    encoded = time.perf_counter()-start
    dest.mkdir(exist_ok=True, parents=True)
    tmp = dest/"field.tmp"
    tmp.write_bytes(raw)
    tmp.replace(dest/"field.sg16")
    start = time.perf_counter()
    reopened = unpack((dest/"field.sg16").read_bytes())
    decoded = time.perf_counter()-start
    assert len(raw)==72+16*len(g)
    distance = np.linalg.norm(g[:,:3]-reopened[:,:3],axis=1)
    extent = np.linalg.norm(np.ptp(g[:,:3],axis=0))
    assert distance.max() < .501*extent/65535. + 5.e-6
    phi = abs((normals(g)*normals(reopened)).sum(1)).clip(0.,1.)
    return dict(points=len(g),raw_bytes=path.stat().st_size,compact_bytes=len(raw),
                 sha256=digest(dest/"field.sg16"),encode_s=encoded,load_s=decoded,
                 mean_shift_mm=1000.*distance.mean(),max_shift_mm=1000.*distance.max(),
                 max_normal_deg=np.rad2deg(np.arccos(phi.min())),max_rgb=float(abs(g[:,11:]-reopened[:,11:]).max()))


@torch.inference_mode()
def readout(s,d,model):
    field = planes(torch.from_numpy(unpack((d/"field.sg16").read_bytes())).cuda())
    order = query_list(s)
    rows,imgs = [],[]
    for i,q in order:
        if q.pose is None:
            continue
        r,z = render(field,q)
        raw = np.rint(q.rgb*255).astype("u1")
        stats = compare(measured(q),z,z)[0]["sg"]
        rows.append(dict(index=i,**stats,sse=int(np.square(raw.astype("i4")-r).sum(dtype="i8")),
                         channels=r.size,ssim=ssim(raw.astype("f")/255.,r.astype("f")/255.)))
        imgs.append((raw,r))
        if len(imgs)==6:
            fill(model,imgs,rows)
    if imgs:
        fill(model,imgs,rows)
    publish(d,"views",rows)
    return dict(planned=len(order),missing=len(order)-len(rows),**summary(rows))


def export(s):
    os.chdir(DOMAIN["smooth"])
    folder = DOMAIN["smooth"] / "external" / s
    ref, = read(folder/"verified.csv")
    ply, = (folder/"goRun/gs/merged").glob("*/point_cloud.ply")
    assert digest(ply)==ref["sha"]
    go_bytes = ply.stat().st_size
    records = []
    model = metric()
    for stride in STRIDES:
        name = f"uniform_3_both{stride}"
        parent = directory("smooth",s,name)
        before, = read(parent/"quality.csv")
        assert before["track"]==ref["track"] and before["map_sha"]==digest(parent/"field.npz")
        dest = ROOT/s/name
        if (dest/"check.csv").exists():
            r, = read(dest/"check.csv")
            assert r["sha256"]==digest(dest/"field.sg16") and r["parent"]==before["map_sha"]
            continue
        row = serialize(parent/"field.npz", dest)
        current = readout(s,dest,model)
        assert all(int(before[k])==int(current[k]) for k in ("valid","planned","views","missing"))
        diff = {"delta_"+f:float(current[f])-float(before[f]) for f in
                ("ok2_pct","ok10_pct","edge10_pct","miss_pct","mae_cm","psnr","ssim","lpips")}
        result = dict(scene=s,stride=stride,arm=name,track=ref["track"],sensor=ref["sensor"],parent=before["map_sha"],
                      go_bytes=go_bytes,go_points=int(ref["points"]),**row,**diff,**current)
        publish(dest,"check",[result])
        print(s,stride,row["compact_bytes"],go_bytes,current["ok10_pct"],current["psnr"],diff["delta_ok10_pct"],flush=True)


def collect():
    rows, summary_rows = [],[]
    for s in SCENES:
        for stride in STRIDES:
            d = ROOT / s / f"uniform_3_both{stride}"
            r, = read(d/"check.csv")
            assert r["sha256"]==digest(d/"field.sg16")
            rows.append(r)
    for split in ("dev","training"):
        for stride in STRIDES:
            z = [x for x in rows if int(x["stride"])==stride and x["scene"].startswith("1_")== (split=="dev")]
            assert len(z)==(4 if split=="dev" else 3)
            def avg(key):
                return mean(float(x[key]) for x in z)
            result = dict(split=split,stride=stride,scenes=len(z),
                smaller=sum(int(x["compact_bytes"])<=int(x["go_bytes"]) for x in z),
                **{k:avg(k) for k in ("points","raw_bytes","compact_bytes","go_bytes","go_points","ok2_pct","ok5_pct",
                    "ok10_pct","edge10_pct","miss_pct","mae_cm","capped_cm","psnr","ssim","lpips",
                    "delta_mae_cm","delta_ok10_pct","delta_psnr","delta_lpips")},
                worst_shift_mm=max(float(x["max_shift_mm"]) for x in z),
                worst_abs_pp=max(abs(float(x["delta_ok10_pct"])) for x in z))
            summary_rows.append(result)
            print(split,stride,*[round(result[k],5) for k in ("compact_bytes","go_bytes","ok10_pct","mae_cm","psnr","lpips","worst_abs_pp")])
    publish(OUT,"compact",rows)
    publish(OUT,"compact_summary",summary_rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.075)
    if sys.argv[1]=="collect":
        collect()
    elif sys.argv[1] in SCENES:
        export(sys.argv[1])
    else:
        raise ValueError("invalid sequence")
