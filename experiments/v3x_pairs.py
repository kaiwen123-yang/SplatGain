"""Matched controls for two post-hoc camera corrections on the extra public sequences."""
import sys
from pathlib import Path
import os
import time

import cv2
import torch
from experiments.v3x_register import ROOT, SRC, EXTRA, publish, read, digest, PUB
from experiments.v3w_stress import direct, metric, evaluate, mask
from experiments.v3l_external import run as external
from experiments.v3x_export import readout
from splatgain.v3x_map import build,load_model
from splatgain.v3w_dense import pack


def paths(s,a):
    assert s in EXTRA
    if a in ("planar","planar_fit"):
        assert s=="2_pioneer_slam3"
        tag, = [r for r in read(PUB/"floor.csv") if r["arm"]==a]
    else:
        assert a in ("depth","joint")
        records = read(PUB/"registration.csv")
        tag, = [r for r in records if r["scene"]==s and r["arm"]==a]
    path = ROOT / a
    assert tag["sha"] == digest(path/"tracks"/(s+".csv"))
    return path


def fields(s,a):
    data = paths(s,a)
    for arm in ("fusion","anchor"):
        direct(data,s,arm)


def run_go(s,a):
    data = paths(s,a)
    external(data,Path(os.environ["GOENV"]),s)
    old, = read(SRC/"external"/s/"verified.csv")
    new, = read(data/"external"/s/"verified.csv")
    assert all(old[k]==new[k] for k in ("sensor","planned","writes","skipped","binary","mapping","config"))


def run_dense(s,a):
    data = paths(s,a)
    source = data/"data"/("rgbd_dataset_freiburg"+s)
    output = data/"maps"/s
    for name in ("compact","learned"):
        d = output/name
        if (d/"sealed.csv").exists():
            assert read(d/"sealed.csv")[0]["sha"] == digest(d/"field.sg16")
            continue
        model = None if name=="compact" else load_model(Path(os.environ["BASE"])/"wide/fit/attention_11/model.pt")
        info = build(source,data/"tracks"/(s+".csv"),d/"field.sg16",model=model)
        publish(d,"sealed",[info])
        print(a,s,name,info["written"],info["bytes"],info["map_to_disk_s"],flush=True)


def score(s,a):
    data = paths(s,a)
    os.chdir(data)
    m = metric()
    ref, = read(data/"external"/s/"verified.csv")
    records = []
    for name in ("go","fusion","anchor","compact","learned"):
        if name in ("compact","learned"):
            dest = data/"maps"/s/name
            info, = read(dest/"sealed.csv")
            assert info["track"] == ref["track"] and info["sensor"]==ref["sensor"]
            assert int(info["written"])==int(ref["writes"]) and digest(dest/"field.sg16")==info["sha"]
            r = readout(s,dest,m)
            size = int(info["bytes"])
            points = int(info["points"])
            fingerprint = info["sha"]
        else:
            src = data/"external"/s if name=="go" else data/"maps"/s/(name+"_0")
            dest = data/f"scores/{s}/{name}_0"
            dest.mkdir(exist_ok=True,parents=True)
            if not (dest/"summary.csv").is_file():
                evaluate(s,name,0,src,dest,m,save_views=False)
            r, = read(dest/"summary.csv")
            assert r["track"]==ref["track"] and r["writes"]==ref["writes"]
            size = (next((src/"goRun/gs/merged").glob("*/point_cloud.ply")) if name=="go" else src/"map.npz").stat().st_size
            points,fingerprint = r["points"],r["map_sha"]
        records.append(dict(scene=s,camera=a,arm=name,bytes_on_disk=size,points=points,fingerprint=fingerprint,
                       sensor=ref["sensor"],track=ref["track"],scheduled=ref["planned"],writes=ref["writes"],
                       **{k:r[k] for k in ("views","planned","missing","valid","ok2_pct","ok5_pct","ok10_pct","mae_cm",
                             "capped_cm","edge10_pct","miss_pct","close_pct","psnr","ssim","lpips")}))
        print(s,a,name,r["ok10_pct"],r["mae_cm"],r["psnr"],flush=True)
    assert all(len({int(x[k]) for x in records})==1 for k in ("views","valid","missing"))
    publish(PUB,f"stress_{s}_{a}",records)


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]!="go":
        torch.cuda.set_per_process_memory_fraction(.08)
    {"go":run_go,"fields":fields,"dense":run_dense,"score":score}[sys.argv[1]](*sys.argv[2:])
