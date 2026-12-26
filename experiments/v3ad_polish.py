"""Dense geometry and brightness controls on three independent tracks and one supplied reference run."""
from statistics import mean
from unittest.mock import patch
from pathlib import Path
import time
import json
import os
import sys
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
import cv2

from experiments.v3ad_sensor import (FAST,DEV,ROOT,INPUT,PUB,CONDITIONS,directory,measure,pairs,
            verify_track,read,publish,digest)
from splatgain.v3x_compact import unpack

ORIGINS = ("orb_dense","orb8","sift8","smooth")
VARIANTS = {"plane":("plane",1.),"mixed":("mixed",1.),"local":("local",1.),"tether":("mixed",5.)}
EXTRA = {p+"_"+a:(8,0,"adjusted") for p in ORIGINS for a in VARIANTS}
TARGET = PUB/"polish"
PROGRAM = FAST/"sgpolish"


def source(key):
    return ROOT/key if key=="smooth" else FAST/key


def process(parent,method,s):
    root = source(parent)
    prev = root/"external"/s
    h, = read(prev/("verified.csv" if parent=="smooth" else "chain.csv"))
    assert h["track"]==digest(root/"tracks"/(s+".csv"))
    variant = parent+"_"+method
    with patch.dict(CONDITIONS,EXTRA):
        out = directory(variant)
    d = out/"external"/s
    stream = d/"mav0"
    stream.mkdir(exist_ok=True,parents=True)
    path = stream/"gt_trajectory.csv"
    file = d/"field.sg16"
    record = d/"chain.csv"
    origin = prev/"mav0"
    if record.exists():
        r, = read(record)
        assert r["tracker"]==digest(PROGRAM) and h["sensor"]==r["sensor"]
        assert r["parent_track"]==h["track"] and digest(file)==r["map_id"]
        assert r["track"]==digest(out/"tracks"/(s+".csv")) and r["pose"]==digest(path)
        return r
    for tag in ("rgb0","depth0"):
        side = stream/tag
        if not side.exists():
            side.symlink_to(origin/tag,target_is_directory=True)
        assert side.samefile(origin/tag)
    settings = VARIANTS[method]
    args = [PROGRAM,origin,path,settings[0],str(settings[1]),"12"]
    env = dict(os.environ,OMP_NUM_THREADS="12",OMP_WAIT_POLICY="PASSIVE")
    start = time.perf_counter()
    clock = subprocess.check_output(args,env=env)
    middle = time.perf_counter()
    result = subprocess.check_output([ROOT/"native/sgmap","--input",stream,"--out",file,
                  "--stride","4","--steps","1"])
    end = time.perf_counter()
    stamp = json.loads(clock)
    report = json.loads(result)
    assert stamp["count"]==int(h["writes"])==report["writes"]
    assert report["camera_csv"]==digest(path) and report["sensor"]==h["sensor"]
    assert report["map_id"]==digest(file) and report["points"]==len(unpack(file.read_bytes()))
    old = read(root/f"tracks/{s}.csv")
    selected = [i for i,r in enumerate(old) if r["T_wc"] and int(r["index"])%8==0]
    clocks = read(path)
    assert len(selected)==len(clocks)
    motion = []
    for i,row in zip(selected,clocks,strict=True):
        r = old[i]
        assert int(row["timestamp"])==round(float(r["rgb_time"])*1.e9)
        T = np.eye(4)
        T[:3,3] = [float(row["p"+x]) for x in "xyz"]
        T[:3,:3] = Rotation.from_quat([float(row["q"+x]) for x in "xyzw"]).as_matrix()
        reference = np.array(json.loads(r["T_wc"]))
        delta = np.linalg.inv(reference)@T
        if i==selected[0]:
            assert np.allclose(reference,T)
        motion.append(np.linalg.norm(delta[:3,3]))
        r["T_wc"] = json.dumps(T.tolist(),separators=(",",":"))
    verify_track(pairs(INPUT/("rgbd_dataset_freiburg"+s))[0],old)
    publish(out/"tracks",s,old)
    meta = dict(scene=s,origin=parent,method=method,variant=variant,parent_track=h["track"],
             writes=int(h["writes"]),track=digest(out/"tracks"/(s+".csv")),sensor=h["sensor"],
             pose=digest(path),map_id=digest(file),size=file.stat().st_size,points=report["points"],
             tracker=digest(PROGRAM),mapper=digest(ROOT/"native/sgmap"),extra_s=middle-start,mapper_s=end-middle,
             mean_mm=1000.*np.mean(motion),peak_mm=1000.*np.max(motion),**stamp)
    publish(d,"chain",[meta])
    print(variant,s,round(meta["extra_s"],3),round(meta["mean_mm"],3),flush=True)
    return meta


def build():
    records = []
    for key in ORIGINS:
        for method in VARIANTS:
            for s in DEV:
                records.append(process(key,method,s))
    publish(TARGET,"chains",records)
    scores = []
    with patch.dict(CONDITIONS,EXTRA):
        for r in records:
            data = measure(r["scene"],r["variant"])
            q, = [x for x in data if x["mode"]=="all"]
            scores.append(q)
    publish(TARGET,"poses",scores)


def score(s):
    import torch
    from experiments.v3x_export import metric,readout,query_list
    from experiments.v3v_score import SUMMARY
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    net = metric()
    records = read(TARGET/"chains.csv")
    results = []
    for r in records:
        if r["scene"]!=s:
            continue
        root = FAST/r["variant"]
        d = root/"external"/s
        assert r["map_id"]==digest(d/"field.sg16") and r["track"]==digest(root/"tracks"/(s+".csv"))
        os.chdir(root)
        query_list.cache_clear()
        if not (d/"summary.csv").exists():
            q = readout(s,d,net)
            publish(d,"summary",[dict(map_sha=r["map_id"],**q)])
        meta, = read(d/"summary.csv")
        assert meta["map_sha"]==r["map_id"]
        base, = read(ROOT/f"smooth/scores/{s}/go_0/summary.csv")
        assert all(meta[k]==base[k] for k in ("valid","views","missing","planned"))
        v = dict(scene=s,variant=r["variant"],views=meta["views"],valid=meta["valid"],
                 writes=r["writes"],table=digest(d/"views.csv"),
                 **{k:meta[k] for k in SUMMARY if k!="points"})
        results.append(v)
        print(s,r["variant"],v["ok10_pct"],v["psnr"],flush=True)
    assert len(results)==len(EXTRA)
    publish(TARGET,s,results)


def collect():
    data = read(TARGET/"chains.csv")
    poses = read(TARGET/"poses.csv")
    scores = [v for s in DEV for v in read(TARGET/(s+".csv"))]
    summary = []
    for label in EXTRA:
        def subset(rows):
            selected = [q for q in rows if q["variant"]==label]
            assert [r["scene"] for r in selected]==list(DEV)
            return selected
        d,p,q = map(subset,(data,poses,scores))
        assert sum(int(r["views"]) for r in q)==81
        for r,h in zip(d,q):
            assert digest(FAST/label/"external"/r["scene"]/"views.csv")==h["table"]
        summary.append(dict(variant=label,writes=sum(int(x["writes"]) for x in d),
                    extra_s=sum(float(x["extra_s"]) for x in d),mapper_s=sum(float(x["mapper_s"]) for x in d),
                    anchor_cm=mean(float(x["anchor_cm"]) for x in p),ate_cm=100.*mean(float(x["ate_rmse_m"]) for x in p),
                    **{k:mean(float(x[k]) for x in q) for k in ("ok10_pct","edge10_pct","mae_cm","miss_pct",
                                          "ok2_pct","psnr","ssim","lpips")}))
    publish(TARGET,"summary",summary)
    print("closed",len(data),len(scores),flush=True)


if __name__=="__main__":
    TARGET.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    key = sys.argv[1]
    if key=="build":
        build()
    elif key=="collect":
        collect()
    elif key in DEV:
        score(key)
    else:
        raise ValueError("unknown step")
