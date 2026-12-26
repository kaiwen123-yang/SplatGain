"""Stress the external executable on the fixed TUM and plant schedules. Record every attempt."""
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
import os
import json
import re
import resource
import subprocess
import sys
import time

import cv2
import numpy as np

from experiments import v3x_clock as clock
from experiments.v3ad_sensor import DEV,ROOT,pairs,digest,read,publish
from experiments.eth_audit import compare

WORK = ROOT/"gopanel"
PUB = Path(__file__).resolve().parents[1]/"results/v3ad/control"
CONFIG = "optimization_params_tum_rgbd_gs.json"
CONFIGS = {
    "rgb":dict(geometry_supervision_enabled=False,require_input_depth=False),
    "retain":dict(keep_all_frames=True),
    "scaled":dict(kf_thresh=3),
    "denser":dict(kf_thresh=3,qtree_thresh=.025,qtree_ring_thresh=.00125),
    "denser_rgb":dict(kf_thresh=3,qtree_thresh=.025,qtree_ring_thresh=.00125,
                      geometry_supervision_enabled=False,require_input_depth=False),
    "shorter":dict(kf_thresh=3,kf_iters=2,non_kf_iters=1,random_kf_num=1,global_gaussian_only_iters=5),
    "half":{},"full":{}
}
ALL = ("plant_3",*DEV)
HIGH = ("half","full")


def origin(s):
    return ROOT/("eth/additional/known" if s=="plant_3" else "smooth")/"external"/s


def schedule(s,c):
    if c not in CONFIGS or s not in ALL or (s=="plant_3" and c in HIGH):
        raise ValueError("unregistered control")
    return WORK/c/"external"/s


def files(d):
    table = read(d/"rgb0/data.csv")
    assert table==read(d/"depth0/data.csv")
    h = sha256()
    for r in table:
        name = r["filename"]
        a = cv2.imread(str(d/"rgb0/data"/name),1)
        b = cv2.imread(str(d/"depth0/data"/name),-1)
        assert b.dtype==np.uint16 and a.shape==(*b.shape,3)
        h.update(a[:,:,::-1].tobytes()+b.astype("<u2").tobytes())
    return table,h.hexdigest()


def resize(src,s,d,factor):
    destination = d/"mav0"
    root = ROOT/f"smooth/data/rgbd_dataset_freiburg{s}"
    records = pairs(root)[0]
    destination.mkdir(exist_ok=True)
    for tag in ("rgb0","cam0","cam1","depth0"):
        (destination/tag/"data").mkdir(exist_ok=True,parents=True)
        (destination/tag/"data.csv").write_bytes((src/"mav0"/tag/"data.csv").read_bytes())
    clocks = read(src/"mav0/rgb0/data.csv")
    offset = factor//2
    for item in clocks:
        name = item["filename"]
        index = int(Path(name).stem)
        assert index%8==0 and int(item["#timestamp [ns]"])==round(records[index][0]*1.e9)
        raw = json.loads(records[index][2])
        for tag,key in (("rgb0","rgb"),("depth0","depth")):
            target = destination/tag/"data"/name
            arr = cv2.imread(str(root/raw[key]),-1)[offset::factor,offset::factor]
            assert arr.shape[:2]==(480//factor,640//factor)
            if not target.exists():
                assert cv2.imwrite(str(target),arr)
            assert np.array_equal(arr,cv2.imread(str(target),-1))
        for tag in ("cam0","cam1"):
            target = destination/tag/"data"/name
            if not target.exists():
                os.link(destination/"rgb0/data"/name,target)
            assert target.samefile(destination/"rgb0/data"/name)
    (destination/"gt_trajectory.csv").write_bytes((src/"mav0/gt_trajectory.csv").read_bytes())


def stage(s,c):
    src = origin(s)
    d = schedule(s,c)
    cfg = d/"config"
    cfg.mkdir(exist_ok=True,parents=True)
    h, = read(src/"verified.csv")
    assert digest(src/"config/okvis2.yaml")==h["config"] and digest(src/"config/se2.yaml")==h["mapping"]
    assert h["binary"]==clock.BINARY
    raw = json.loads((src/"config"/CONFIG).read_text())
    assert raw["geometry_supervision_enabled"] and raw["require_input_depth"] and raw["kf_thresh"]==50
    assert raw["global_gaussian_only_iters"]==20 and not raw["keep_all_frames"]
    raw.update(CONFIGS[c])
    (cfg/CONFIG).write_text(json.dumps(raw,indent=2))
    f = {"full":1,"half":2}.get(c,4)
    if f==4:
        if not (d/"mav0").exists():
            (d/"mav0").symlink_to(src/"mav0",target_is_directory=True)
        assert (d/"mav0").samefile(src/"mav0")
    else:
        resize(src,s,d,f)
    for name in ("okvis2.yaml","se2.yaml"):
        text = (src/"config"/name).read_text()
        if f<4:
            w,hg = 640//f,480//f
            focal,cx,cy = 525./f,(319.5-f//2)/f,(239.5-f//2)/f
            if name=="okvis2.yaml":
                for old,new in (("[160, 120]",f"[{w}, {hg}]"),("[131.25, 131.25]",f"[{focal}, {focal}]"),
                                ("[79.625, 59.625]",f"[{cx}, {cy}]")):
                    assert text.count(old)==3
                    text = text.replace(old,new)
            else:
                for key,value in dict(width=w,height=hg,fx=focal,fy=focal,cx=cx,cy=cy).items():
                    text,n = re.subn(r"(?m)^([ \t]*"+key+r": )[0-9.]+[ \t]*$",lambda m:m[1]+str(value),text)
                    assert n==1
        (cfg/name).write_text(text)
    table,checksum = files(d/"mav0")
    assert len(table)==int(h["writes"])
    if f==4:
        assert checksum==h["sensor"]
    assert (d/"mav0/gt_trajectory.csv").read_bytes()==(src/"mav0/gt_trajectory.csv").read_bytes()
    return d,h,table,checksum,raw


def run(s,c):
    d = schedule(s,c)
    if (d/"attempt.csv").exists():
        prev, = read(d/"attempt.csv")
        assert prev["params"]==digest(d/"config"/CONFIG) and prev["log"]==digest(d/"process.log")
        return
    d,h,table,sensor,params = stage(s,c)
    with patch.object(clock,"SMOOTH",WORK/c):
        cmd,cwd,env = clock.command(s,"go",d)
    env["GOFUSION_QTREE_STATS"] = "1"
    with (d/"process.log").open("xb") as f:
        start = time.monotonic()
        status = subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        elapsed = time.monotonic()-start
    msg = (d/"process.log").read_text(errors="replace")
    items = [(int(x),int(y)) for x,y in re.findall(r"SG8 RETURN (\d+) (\d+)",msg)]
    times = [int(x["#timestamp [ns]"]) for x in table]
    iters = params["global_gaussian_only_iters"]
    accepted = (not status and items==list(zip(times,times)) and "Processing complete." in msg and
            "GS integration failed" not in msg and "SG8 DROP" not in msg and f"{iters}/{iters}" in msg)
    resolution = {"half":320,"full":640}.get(c,160)
    hrow = dict(scene=s,variant=c,accepted=int(accepted),status=status,writes=len(table),returns=len(items),
         width=resolution,steps=iters,process_s_overlapped=elapsed,track=h["track"],sensor=sensor,
         keyframes="",points="",bytes="",max_m="",max_rad="",output="",binary=h["binary"],
         config=digest(d/"config/okvis2.yaml"),mapping=digest(d/"config/se2.yaml"),params=digest(d/"config"/CONFIG),
         log=digest(d/"process.log"))
    if accepted:
        pose = compare(d/"mav0/gt_trajectory.csv",d/"goRun/gt_trajectory.csv-gs.csv")
        assert pose["rows"]==len(table) and max(pose["max_m"],pose["max_rad"])<1.e-6
        summary, = read(next((d/"goRun").glob("*summary.csv")))
        ply, = (d/"goRun/gs/merged").glob("*/point_cloud.ply")
        hrow.update(keyframes=int(summary["keyframes"]),points=int(summary["final_global_gaussian_count"]),
                    bytes=ply.stat().st_size,max_m=pose["max_m"],max_rad=pose["max_rad"],output=digest(ply))
        publish(d,"verified",[dict(track=h["track"],sensor=sensor,sha=hrow["output"],writes=len(table),
                            points=hrow["points"],binary=clock.BINARY)])
    publish(d,"attempt",[hrow])
    print(s,c,status,accepted,len(items),hrow["keyframes"],hrow["points"],elapsed,flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    run(*sys.argv[1:3])
