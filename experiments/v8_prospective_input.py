"""Sensor-only registration for the precommitted transfer. Keep all incomplete schedules."""
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_native import NATIVE,verify
from experiments.v8_prospective import SCENES,STUDY,SOURCE,folder
from splatgain.v3.tum import pairs,role
from splatgain.v7_stream import checked_stream
from splatgain.v8_deploy import observations


INPUT=STUDY/"inputs"


def prepare(s):
    cv2.setNumThreads(1)
    assert s in SCENES
    meta=json.loads((SOURCE/(s+".json")).read_text())
    assert meta["scene"]==s
    clock=pairs(folder(s))[0]
    planned=len(clock[::8])
    record=dict(scene=s,source=meta["archive_measured_sha256"],planned=planned,matched=len(clock),
                queries=len(clock[39::40]),tracker=verify()["track"],sensor="",camera="",registration="",
                writes=0,valid=0,complete=0)
    d=INPUT/s
    d.mkdir(parents=True,exist_ok=False)
    cmd=[NATIVE/"track","--input",folder(s),"--out",d/"tracker","--stride","4","--method","orb",
         "--features","512","--threads","6","--refit","direct","--alignment","symmetric"]
    with (d/"front.log").open("xb")as log:
        p=subprocess.run(cmd,env=dict(os.environ,OMP_NUM_THREADS="6",OMP_WAIT_POLICY="PASSIVE"),
                         stdout=log,stderr=subprocess.STDOUT)
    record.update(status=p.returncode,log=sha(d/"front.log"))
    if p.returncode==0:
        info=json.loads((d/"front.log").read_text())
        assert info["pairs"]==len(clock) and info["scheduled"]==planned
        reg=read(d/"tracker/registration.csv")
        assert [int(r["index"])for r in reg]==list(range(0,len(clock),4))
        assert all(role(int(r["index"]),40)=="sensor"for r in reg)
        src=d/"tracker/mav0"
        frames=read(src/"rgb0/data.csv")
        selected=[int(Path(r["filename"]).stem)for r in frames]
        assert selected==[int(t["index"])for t in reg if int(t["located"])and int(t["index"])%8==0]
        assert len(selected)==info["writes"]
        assert all(role(i,40)=="sensor" for i in selected)
        for i,v in zip(selected,frames,strict=True):
            assert int(v["#timestamp [ns]"])==round(clock[i][0]*1.e9)
        n=len(selected)
        sensor=checked_stream(src/"coarse.bin",n)
        record.update(writes=n,valid=int(n>=8),complete=int(n==planned),sensor=sensor,
                      camera=sha(src/"gt_trajectory.csv"),registration=sha(d/"tracker/registration.csv"))
        if n>=8:
            t,c,z=observations(src)
            assert len(t)==n
            for sub in ("rgb0","depth0"):
                (src/sub/"data").mkdir(exist_ok=False)
            for j,line in enumerate(frames):
                name=line["filename"]
                assert cv2.imwrite(str(src/"rgb0/data"/name),c[j,:,:,::-1])
                assert cv2.imwrite(str(src/"depth0/data"/name),z[j])
            from experiments.v3ad_baseline import files
            labels,h=files(src)
            assert h==sensor and len(labels)==n
    atomic(d/"seal.json",record)
    print(s,record["status"],record["planned"],record["writes"],record["valid"],flush=True)


def get(s):
    assert s in SCENES
    d=INPUT/s
    r=json.loads((d/"seal.json").read_text())
    assert r["scene"]==s and r["log"]==sha(d/"front.log")
    assert r["tracker"]==verify()["track"]
    if r["valid"]:
        src=d/"tracker/mav0"
        assert sha(src/"gt_trajectory.csv")==r["camera"] and sha(d/"tracker/registration.csv")==r["registration"]
        assert checked_stream(src/"coarse.bin",r["writes"])==r["sensor"]
    return r


def reference_input(s):
    # Adapters for the original external control and query-origin convention.
    r=get(s)
    assert r["valid"]
    t=observations(INPUT/s/"tracker/mav0")[0]
    return None,None,(525.,525.,319.5,239.5),t,None


def queue(group="prospective_input"):
    items=read(ROOT/"results/prospective_data.csv")
    assert [r["scene"]for r in items]==list(SCENES)
    jobs={s:(set(),"v8_prospective_input",[s],[f"prospective/inputs/{s}/seal.json",
            f"prospective/inputs/{s}/front.log"])for s in SCENES}
    run(group,jobs,3)
    save("prospective_input",[get(s)for s in SCENES])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["--resume"]:
        queue("transfer_input")
    elif sys.argv[1:]:
        prepare(sys.argv[1])
    else:
        queue()
