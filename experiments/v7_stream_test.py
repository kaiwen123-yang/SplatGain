"""Instrumented replay. A shared GPU functional check is never an isolated runtime comparison."""
import os
import sys
import json
import subprocess
import numpy as np
from unittest.mock import patch
from experiments.v7_map import ROOT,TUM,read,run,emit,sha
from experiments.v5_summary import verify_group
from experiments.v3ad_sensor import source_folder
from experiments import v4_read
from splatgain.v7_stream import checked_stream
from splatgain.v5_wire import decode
from splatgain.v3x_compact import unpack

HOME=ROOT/"stream_test"


def command(dest,policy,order,overlap=False):
    reg,=read(ROOT/"results/inference.csv")
    argv=[sys.executable,"-B","-m","splatgain.v7_stream","--input",*(source_folder(s,4)for s in order),
          "--output",dest,"--weights",ROOT/"inference"/reg["file"],"--sha256",reg["sha256"],
          "--build-root",ROOT,"--policy",policy,"--threads","20"]
    return argv+(["--pipeline"]if overlap else [])


def verify(dest,mode,order):
    info=json.loads((dest/"session.json").read_text())
    assert info["mode"]==mode and len(info["records"])==len(order)
    assert info["tracker"]==sha(ROOT/"stream_native/track")and info["mapper"]==sha(ROOT/"stream_native/seed.so")
    expected,=read(ROOT/"results/inference.csv")
    old=read(ROOT/"results/quiet_batch.csv")
    rows=[]
    for j,(s,item)in enumerate(zip(order,info["records"],strict=True)):
        f=dest/f"{j:04d}"
        p=f/"tracker/mav0"
        base=ROOT/"quiet/0/protected"/s
        src=base/"tracker/mav0"
        q,=[r for r in old if r["scene"]==s and r["arm"]=="protected"and r["rep"]=="0"]
        assert item==json.loads((f/"result.json").read_text())and item["model"]==info["model"]==expected["sha256"]
        assert item["writes"]==item["scheduled"]==int(q["writes"])
        assert item["camera"]==q["camera"]==sha(p/"gt_trajectory.csv")
        assert item["sensor"]==q["sensor"]==checked_stream(p/"coarse.bin",item["writes"])
        assert item["registration"]==sha(base/"tracker/registration.csv")==sha(f/"tracker/registration.csv")
        for name in ("rgb0/data.csv","depth0/data.csv","links.f64","fine.bin"):
            assert sha(src/name)==sha(p/name)
        assert item["initial"]==sha(f/"seed.sg16")
        assert item["points"]==len(decode((f/"field.sgx").read_bytes()))and item["field"]==sha(f/"field.sgx")
        before=unpack((base/"seed.sg16").read_bytes())
        new=unpack((f/"seed.sg16").read_bytes())
        rows.append(dict(scene=s,mode=mode,identical_seed=int(np.array_equal(new,before)),
                   identical_map=int(item["field"]==q["map_id"]),tracker=info["tracker"],mapper=info["mapper"],**item))
    return rows


def build(mode):
    folder=HOME/mode
    folder.parent.mkdir(parents=True,exist_ok=True)
    order=TUM if mode=="serial"else TUM[::-1]
    if not (folder/"session.json").exists():
        log=HOME/(mode+".log")
        with log.open("xb")as f:
            subprocess.run(command(folder,"protected",order,mode=="overlap"),stdout=f,stderr=f,check=True)
    info=verify(folder,mode,order)
    emit.save("stream_"+mode,info)


def assess(s):
    paths=[]
    for mode in ("serial","overlap"):
        q,=[r for r in read(ROOT/"results"/f"stream_{mode}.csv")if r["scene"]==s]
        paths.append((mode,HOME/mode/f"{int(q['index']):04d}"/"field.sgx",q["field"]))
    with patch.object(v4_read,"unpack",decode):
        result=v4_read.evaluate(s,paths,HOME/"views"/s,"symmetric")
    emit.save("stream_"+s,result)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        tag=sys.argv[1]
        (assess if tag in TUM else build)(tag)
    else:
        verify_group(ROOT,"quiet",5)
        tasks={m:(set(),"v7_stream_test",[m],[f"results/stream_{m}.csv",f"stream_test/{m}/session.json"])
               for m in ("serial","overlap")}
        deps=set(tasks)
        for s in TUM:
            tasks[s]=(deps,"v7_stream_test",[s],["results/stream_"+s+".csv"])
        run("stream_test",tasks,2)
        emit.save("stream_maps",[r for s in TUM for r in read(ROOT/"results"/f"stream_{s}.csv")])
