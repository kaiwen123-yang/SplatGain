"""Run the independent retained-frame GOFusion comparator on the exact synthetic sensor input."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v3af_clock import EXTERNAL,CONFIG,PARAMS,clock
from experiments.v3ad_baseline import files
from experiments.eth_external import configure
from experiments.eth_audit import compare
from experiments.v8_icl_data import ALL,key,get,SMALL,HOME
from experiments.v8_icl_source import slots

DEST=HOME/"external"


def sensor(d,t,c,z,j):
    src=d/"mav0"
    for k in ("rgb0","depth0"):
        (src/k/"data").mkdir(exist_ok=False,parents=True)
    lines=["#timestamp [ns],filename"]
    stamps=[]
    rows=["timestamp,px,py,pz,qx,qy,qz,qw"]
    account=sha256()
    ids=slots(j)[0][:len(t)]
    for n,T,color,depth in zip(ids,t,c,z,strict=True):
        ns=1000*10**9+round((n-1)*1.e9/30)
        stamps.append(ns)
        name=f"{n:06d}.png"
        assert cv2.imwrite(str(src/"rgb0/data"/name),color[:,:,::-1])
        assert cv2.imwrite(str(src/"depth0/data"/name),depth)
        account.update(color.tobytes()+depth.astype("<u2").tobytes())
        q=Rotation.from_matrix(T[:3,:3]).as_quat()
        rows.append(str(ns)+","+",".join(format(float(x),".17g")for x in (*T[:3,3],*q)))
        lines.append(f"{ns},{name}")
    for k in ("rgb0","depth0"):
        (src/k/"data.csv").write_text("\n".join(lines)+"\n")
    for k in ("cam0","cam1"):
        (src/k).symlink_to(src/"rgb0",target_is_directory=True)
    (src/"gt_trajectory.csv").write_text("\n".join(rows)+"\n")
    batch,h=files(src)
    assert len(batch)==len(t) and h==account.hexdigest()
    cfg=d/"config"
    cfg.mkdir()
    fx,fy,cx,cy=SMALL
    K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    for k in (CONFIG,"okvis2.yaml","se2.yaml"):
        raw=(EXTERNAL/"external/1_desk/config"/k).read_text()
        (cfg/k).write_text(configure(raw,K,k))
    assert sha(cfg/CONFIG)==PARAMS
    return src,stamps,h


def perform(d,arr,label,tmp):
    cv2.setNumThreads(1)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    d.mkdir(exist_ok=False,parents=True)
    src,stamps,sig=sensor(tmp/"external"/label,*arr,label[0])
    with patch.object(clock,"SMOOTH",tmp):
        args,wd,env=clock.command(label,"go",d)
        log=d/"stdout.log"
        with log.open("xb")as out:
            proc=subprocess.run(args,cwd=wd,env=env,stdout=out,stderr=out)
    text=log.read_text(errors="replace")
    pairs=[(int(x),int(y)) for x,y in re.findall(r"SG8 RETURN (\d+) (\d+)",text)]
    exact=pairs==[(x,x) for x in stamps]
    clean="SG8 DROP"not in text and "GS integration failed"not in text
    complete="20/20"in text and "Processing complete."in text
    valid=proc.returncode==0 and exact and clean and complete
    row=dict(scene=label,writes=len(stamps),reported=len(pairs),status=proc.returncode,
             exact=int(exact),clean=int(clean),complete=int(complete),valid=0,
             keyframes=0,points=0,max_m="",max_rad="",size=0)
    path=d/"goRun"
    out=path/"gs"/"merged"/("iteration_"+str(len(stamps)))/"point_cloud.ply"
    if valid:
        delta=compare(src/"gt_trajectory.csv",path/"gt_trajectory.csv-gs.csv")
        report,=read(next(path.glob("*run_summary.csv")))
        row.update(keyframes=int(report["keyframes"]),points=int(report["final_global_gaussian_count"]),
                   max_m=delta["max_m"],max_rad=delta["max_rad"])
        valid=delta["rows"]==row["keyframes"]==len(stamps) and max(delta["max_m"],delta["max_rad"])<1.e-6
        if valid and out.is_file():
            row.update(valid=1,size=out.stat().st_size)
    meta=dict(report=row,log=sha(log),binary=clock.BINARY,params=PARAMS,sensor=sig,
              input_camera=sha(src/"gt_trajectory.csv"),field=sha(out) if out.is_file() else "")
    atomic(d/"receipt.json",meta)
    print(row,flush=True)
    return row


def receipt(label):
    root=DEST/label
    raw=json.loads((root/"receipt.json").read_text())
    assert raw["log"]==sha(root/"stdout.log") and raw["params"]==PARAMS and raw["binary"]==clock.BINARY
    row=raw["report"]
    assert row["scene"]==label
    path=root/"goRun"/"gs"/"merged"/("iteration_"+str(row["writes"]))/"point_cloud.ply"
    if row["valid"]:
        assert raw["field"]==sha(path) and path.stat().st_size==row["size"]
    return row,path if row["valid"] else None


def build(args):
    assert args in ALL
    label=key(*args)
    with TemporaryDirectory(dir=ROOT/"tmp") as temp:
        perform(DEST/label,get(*args,packet=False),label,Path(temp))
    receipt(label)


def queue():
    assert (ROOT/"receipts/icl_data.exit").read_text().strip()=="0"
    jobs={}
    for args in ALL:
        label=key(*args)
        jobs[label]=(set(),"v8_icl_go",list(args),[f"icl/external/{label}/receipt.json",f"icl/external/{label}/stdout.log"])
    run("icl_go",jobs,2)
    save("icl_go",[receipt(key(*a))[0] for a in ALL])


if __name__=="__main__":
    os.umask(0o077)
    build(tuple(sys.argv[1:])) if sys.argv[1:] else queue()
