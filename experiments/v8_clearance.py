"""Test the centre and projected shape of the exact timed TUM fields on the common low-resolution writes."""
import fcntl
import json
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter

import torch
import numpy as np
from experiments.v4_queue import ROOT, run, sha, atomic
from experiments.v4_sources import TUM, read
from experiments.v4_controls import save
from experiments.v8_store import init, gpu, store, reopen, parts
from experiments.v8_optimize import serialize
from experiments.v7_native_support import input_data
from splatgain.v7_stream import checked_stream
from splatgain.v8_clear import measure,update


ARMS = ("base","move","clear","edge","guard","firm","hybrid","paint","tint")
GROUPS = (("budget",0,"coarse"),("budget",0,"short"),("budget",0,"all"),
          ("equity",2,"capped"),("equity",2,"detail"))
SOURCE = Path(__file__).resolve().parents[1]/"src/splatgain/native/v8_clearance.cpp"
DEST = ROOT/"clearance"


def compile_lib():
    binary = ROOT/"tmp"/("clearance-"+sha(SOURCE)[:24]+".so")
    with binary.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not binary.is_file():
            tmp = binary.with_suffix(".tmp")
            subprocess.run(["g++","-std=c++17","-O3","-fPIC","-Wall","-Wextra","-Werror","-fopenmp",
                            "-shared",str(SOURCE),"-o",str(tmp)],check=True)
            tmp.replace(binary)
    return binary


def source(s, mode):
    tag,j,_ = next(v for v in GROUPS if v[2]==mode)
    item, = [t for t in read(ROOT/"results"/(tag+".csv"))if t["arm"]==mode and t["scene"]==s and int(t["rep"])==j]
    folder = ROOT/tag/str(j)/mode/f"{int(item['position']):04d}"
    data = folder/"field.bin"
    record = json.loads((folder/"result.json").read_text())
    assert sha(data)==item["map_id"]==record["field"]
    raw=folder/"tracker/mav0"
    assert checked_stream(raw/"coarse.bin",int(item["writes"]))==record["sensor"]
    assert sha(raw/"gt_trajectory.csv")==item["camera"]==record["camera"]
    k,poses,d,c = input_data(raw,int(item["writes"]))
    t = np.tile(np.eye(4),(len(d),1,1))
    t[:,:3] = poses
    return data.read_bytes(),(k,np.linalg.inv(t),d,c)


def build(s,mode):
    out=DEST/s/mode
    out.mkdir(parents=True,exist_ok=False)
    lib=compile_lib()
    data,stream=source(s,mode)
    pair=parts(data)
    start=perf_counter()
    info=measure(pair,*stream,lib,workers=4)
    spent=perf_counter()-start
    ledger,stats=[],[]
    for action in ARMS:
        tick=perf_counter()
        fields=[update(g,b,action)for g,b in zip(pair,info,strict=True)]
        raw=data if action=="base" else serialize(data,fields,color=action=="paint")
        ledger.append(store(out,action,raw,len(data)))
        stats.append(dict(scene=s,method=mode,arm=action,size=len(raw),frames=len(stream[2]),
                          support_s=spent,update_check_s=perf_counter()-tick,
                          touched=sum(int((g!=h).any(1).sum())for g,h in zip(pair,fields,strict=True)),
                          old=len(pair[0]),extra=len(pair[1])))
    atomic(out/"sealed.json",ledger)
    save(f"clearance_{s}_{mode}",stats)


@torch.inference_mode()
def score(s):
    init()
    from experiments.v8_panel import maps,score as panel,validate
    fields=[v for v in maps(s,False)if v[0] in ("compact","separate")]
    for _,_,mode in GROUPS:
        fields.extend((mode+"__"+name,tuple(gpu(v)for v in parts(raw)),"mix_rgb")
                      for name,raw in reopen(DEST/s/mode,ARMS))
    rows=panel(s,fields)
    validate(s,rows)
    for tag,j,mode in GROUPS:
        old,=[r for r in read(ROOT/f"results/{tag}_score.csv") if r["scene"]==s and r["arm"]==f"{mode}_{j}"]
        for a in ("base","paint"):
            cur,=[r for r in rows if r["arm"]==mode+"__"+a]
            for key in ("ok2","ok10","miss","close","distant","r3_hit","r7_hit"):
                assert int(old[key])==cur[key]
            if a=="base":
                assert int(old["sse"])==cur["sse"]
    save("clearance_score_"+s,rows)


def queue():
    jobs={}
    for s in TUM:
        for _,_,m in GROUPS:
            names=[f"clearance/{s}/{m}/{k}.bin"for k in ARMS]
            jobs[s+"_"+m] = (set(),"v8_clearance",["build",s,m],names+
                               [f"clearance/{s}/{m}/sealed.json",f"results/clearance_{s}_{m}.csv"])
    all_maps=set(jobs)
    for s in TUM:
        jobs["read_"+s]=(all_maps,"v8_clearance",["score",s],[f"results/clearance_score_{s}.csv"])
    run("clearance",jobs,4)
    save("clearance_cost",[r for s in TUM for _,_,m in GROUPS for r in read(ROOT/f"results/clearance_{s}_{m}.csv")])
    save("clearance_score",[r for s in TUM for r in read(ROOT/f"results/clearance_score_{s}.csv")])


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        {"build":build,"score":score}[sys.argv[1]](*sys.argv[2:])
    else:
        queue()
