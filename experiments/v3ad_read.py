"""Score maps from raw registration, with an independent integration on the very same sensors."""
from pathlib import Path
from unittest.mock import patch
import sys
import os
import time
import subprocess

import cv2
import torch
from experiments.v3ad_sensor import DEV,ROOT,FAST,PUB,CONDITIONS,directory,read,publish,digest
from experiments.v3x_export import metric,readout
from experiments.v3l_score import evaluate,query_list
from experiments import v3l_external as go
from experiments.eth_audit import compare
from experiments.v3v_score import SUMMARY


def setup(data,env,s,folder):
    assert folder==data/"external"/s
    h, = read(folder/"chain.csv")
    assert digest(data/"tracks"/(s+".csv"))==h["track"]
    raw = folder/"mav0"
    rgb = raw/"rgb0"
    for cam in ("cam0","cam1"):
        if not (raw/cam).exists():
            (raw/cam).symlink_to(rgb,target_is_directory=True)
        assert (raw/cam).samefile(rgb)
    ref = ROOT/"smooth"/"external"/s
    before, = read(ref/"verified.csv")
    cfg = folder/"config"
    cfg.mkdir(exist_ok=True)
    for filename in ("okvis2.yaml","se2.yaml","optimization_params_tum_rgbd_gs.json"):
        src = ref/"config"/filename
        tgt = cfg/filename
        if not tgt.exists():
            tgt.write_bytes(src.read_bytes())
        assert digest(tgt)==digest(src)
    assert before["config"]==digest(cfg/"okvis2.yaml") and before["mapping"]==digest(cfg/"se2.yaml")
    clock = [(int(r["#timestamp [ns]"]),r["filename"]) for r in read(rgb/"data.csv")]
    assert len(clock)==int(h["writes"])
    return clock,dict(scene=s,planned=int(h["scheduled"]),writes=len(clock),
                skipped=int(h["scheduled"])-len(clock),track=h["track"],sensor=h["sensor"],
                width=160,height=120,detection=8,config=before["config"],mapping=before["mapping"])


def external(root,s):
    d = root/"external"/s
    result = d/"baseline.csv"
    if result.exists():
        return read(result)[0]["accepted"]=="1"
    now = time.perf_counter()
    failure = ""
    with patch.object(go,"stage",setup):
        try:
            go.run(root,Path(os.environ["GOENV"]),s)
        except (subprocess.CalledProcessError,ValueError) as e:
            if not (d/"goRun/run.log").exists():
                raise
            failure = type(e).__name__
    elapsed = time.perf_counter()-now
    log = d/"goRun/run.log"
    record = dict(scene=s,accepted=int(not failure),error=failure,
                  process_plus_check_s=elapsed,log=digest(log),rows=0,max_m="",max_rad="",
                  input_sha=digest(d/"mav0/gt_trajectory.csv"),export_sha="")
    if not failure:
        r = compare(d/"mav0/gt_trajectory.csv",d/"goRun/gt_trajectory.csv-gs.csv")
        h, = read(d/"chain.csv")
        assert r["rows"]==int(h["writes"]) and max(r["max_m"],r["max_rad"])<1.e-6
        record.update(r)
    publish(d,"baseline",[record])
    return not failure


def run(variant):
    root = directory(variant)
    os.chdir(root)
    query_list.cache_clear()
    records,attempts = [],[]
    net = None
    for s in DEV:
        d = root/"external"/s
        h, = read(d/"chain.csv")
        assert digest(d/"field.sg16")==h["map_id"]
        assert h["track"]==digest(root/"tracks"/(s+".csv"))
        ok = external(root,s)
        attempts.extend(read(d/"baseline.csv"))
        if net is None:
            net = metric()
        if not (d/"summary.csv").exists():
            report = readout(s,d,net)
            publish(d,"summary",[dict(map_sha=h["map_id"],**report)])
        x, = read(d/"summary.csv")
        assert x["map_sha"]==h["map_id"]
        values = [("ours",x,int(h["points"]),int(h["size"]),d/"views.csv")]
        if ok:
            out = d/"goRun"
            if not (out/"summary.csv").exists():
                evaluate(s,"go",0,d,out,net,save_views=False)
            y, = read(out/"summary.csv")
            assert all(x[k]==y[k] for k in ("views","valid","planned","missing"))
            ply, = (out/"gs/merged").glob("*/point_cloud.ply")
            assert digest(ply)==y["map_sha"]
            values.append(("go",y,int(y["points"]),ply.stat().st_size,out/"per_view.csv"))
        for name,v,n,size,views in values:
            records.append(dict(scene=s,variant=variant,arm=name,writes=h["writes"],sensor=h["sensor"],
                  track=h["track"],points=n,bytes=size,map_id=v["map_sha"],table=digest(views),
                  **{k:v[k] for k in ("views","valid","missing",*SUMMARY) if k!="points"}))
            print(variant,s,name,h["writes"],v["ok10_pct"],v["psnr"],flush=True)
    assert len(records)==4+sum(int(r["accepted"]) for r in attempts)
    assert sum(int(x["views"]) for x in records if x["arm"]=="ours")==81
    publish(PUB,variant+"_integrations",attempts)
    publish(PUB,variant+"_scores",records)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    if sys.argv[1] not in CONDITIONS:
        raise ValueError("not registered")
    run(sys.argv[1])
