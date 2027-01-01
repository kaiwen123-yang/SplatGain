"""Test on the same sealed development maps whether foreground harm can be predicted."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.v10_protocol import DEV, SEEDS, LAPS, check_code, digest, run_root, record, write_table, seal, verify
from experiments.v10_queue import checked

NAMES=("analytic",*(f"{k}_{n}"for n in SEEDS for k in ("joint","plain")))
ARMS=tuple(f"{name}_{suffix}" for name in NAMES for suffix in ("guard","shuffle"))
SHARDS=tuple((s,) for s in LAPS)+(tuple(s for s in DEV if s not in LAPS),)


def base(root,s):
    return (root/("B" if s in LAPS else "A")/s/"base.bin").read_bytes()


def make(root,s,path):
    from experiments.v10_maps import split,denser,layers,render,library,write_file
    from experiments.v9_peaks import kernel,LIB
    from splatgain.v10_veto import veto
    path.mkdir()
    src,_=split(s)
    if s in LAPS:
        src=denser(s,src)
    pair=tuple(g for g,_ in layers(base(root,s)))
    t,k,z=src[:3]
    ref=render(pair,t,k,z,library())
    peak=kernel(LIB)
    log=[]
    for key in NAMES:
        raw=(root/"Maps"/s/(key+".bin")).read_bytes()
        guard,control,info=veto(raw,t,k,z,ref,peak)
        write_file(path,key+"_guard",guard)
        write_file(path,key+"_shuffle",control)
        log.append(dict(scene=s,arm=key,writes=len(t),**info))
    write_table(path/"decisions.csv",log)
    seal(path,dict(scene=s))
    print("sealed",s,len(log),flush=True)


def grade(root,s,path,cnn):
    from experiments.v10_maps import held_views, split, queries, measure
    assert verify(path)["scene"]==s
    extra={a:(path/(a+".bin")).read_bytes()for a in ARMS}
    records=[]
    for b in ("held","query"):
        it=held_views(split(s)[1]) if b=="held" else queries(s)
        data=measure({"base":base(root,s)},extra,it,dict(task="Guard",scene=s,subset=b),cnn)
        records.extend(data)
        print("read",s,b,len(data),flush=True)
    write_table(path.parent/(s+".csv"),records)


def part(root,mode,shard):
    from experiments.v8_store import init
    init()
    if mode=="read":
        from experiments.v3o_controls import metric
        cnn=metric()
    for s in SHARDS[shard]:
        path=root/"Guard"/s
        if mode=="build":
            make(root,s,path)
        else:
            grade(root,s,path,cnn)


def run(root):
    from experiments.v4_sources import read
    dest=root/"Guard"
    assert not dest.exists()
    dest.mkdir()
    for stage in ("A","B","Maps","Read"):
        checked(root,stage)
    for mode in ("build","read"):
        def worker(i):
            with (dest/f"{mode}{i}.log").open("xb")as f:
                subprocess.run([sys.executable,"-B","-m","experiments.v10_guard",mode,str(i)],
                               stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(max_workers=4)as pool:
            list(pool.map(worker,range(4)))
        if mode=="build":
            for s in DEV:
                assert verify(dest/s)["scene"]==s
            record(dest/"maps.json",{s:digest(dest/s/"seal.json")for s in DEV})
    rows=[r for s in DEV for r in read(dest/(s+".csv"))]
    decisions=[r for s in DEV for r in read(dest/s/"decisions.csv")]
    assert len(rows)==900 and len(decisions)==105
    original={(v["scene"],v["subset"],v["reader"]):v for v in read(root/"Read"/"quality.csv")if v["arm"]=="base"}
    for v in rows:
        if v["arm"]=="base":
            b=original[v["scene"],v["subset"],v["reader"]]
            assert all(v[k]==b[k]for k in ("ok2","ok10","r3_hit","r7_hit","sse","miss","valid","views"))
    write_table(dest/"quality.csv",rows)
    write_table(dest/"decisions.csv",decisions)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    os.umask(0o077)
    root=run_root()
    check_code(root)
    if len(sys.argv)==3:
        _,mode,num=sys.argv
        assert mode in ("read","build") and int(num) in range(4)
        part(root,mode,int(num))
    else:
        assert len(sys.argv)==1
        stamp=root/"status/Guard.json"
        assert not stamp.exists()
        rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        meta=dict(stage="Guard",commit=rev,exit=1,revision=digest(root/"revision.json"),start_ns=time.time_ns())
        try:
            run(root)
            check_code(root)
            meta.update(seal=seal(root/"Guard",dict(stage="Guard",commit=rev)),exit=0)
        finally:
            meta["end_ns"]=time.time_ns()
            record(stamp,meta)
