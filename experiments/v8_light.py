"""Read, protect and correct an independently timed field using only its admitted low-resolution writes."""
from time import perf_counter
import os
import sys

import numpy as np
import torch
from experiments.v4_controls import save
from experiments.v4_queue import ROOT, run, atomic
from experiments.v4_sources import read,TUM
from experiments.v8_clearance import source, DEST, ARMS as PREVIOUS
from experiments.v8_store import gpu, init, parts, reopen, store
from experiments.v8_optimize import serialize
from splatgain.v8_tint import correct


OUTPUT = ROOT/"light"
MODES = ("capped","detail","all")
GUARDS = ("guard","firm","edge")
STEPS = (1,4)
LABELS = tuple(f"{g}_{k}{j}" for g in GUARDS for k in ("unit","anchor")for j in STEPS)


def build(s,m):
    init()
    dest=OUTPUT/s/m
    dest.mkdir(parents=True,exist_ok=False)
    _,(k,t,z,c)=source(s,m)
    poses,d,rgb=gpu(t),gpu(z.astype("f")*.2),gpu(c,torch.uint8)
    before=dict(reopen(DEST/s/m,PREVIOUS))
    outputs,logs=[],[]
    for guard in GUARDS:
        data=before[guard]
        clouds=[gpu(v)for v in parts(data)]
        for key in ("unit","anchor"):
            tic=perf_counter()
            for j,color,stats in correct(clouds,poses,k,d,rgb,step=4,anchored=key=="anchor",mode="pair",batch=8):
                if j not in STEPS:
                    continue
                torch.cuda.synchronize()
                label=f"{guard}_{key}{j}"
                arrays=[torch.cat([g[:,:11],q],1).cpu().numpy()for g,q in zip(clouds,color,strict=True)]
                raw=serialize(data,arrays,color=True)
                assert all(np.array_equal(v[:,:11],a[:,:11])for v,a in zip(parts(raw),arrays,strict=True))
                outputs.append(store(dest,label,raw,len(data)))
                logs.append(dict(scene=s,method=m,arm=label,elapsed=perf_counter()-tic,writing_sse=stats[0],
                                 before_sse=stats[1],weight=stats[2],peak=torch.cuda.max_memory_allocated()))
    assert tuple(v["arm"]for v in outputs)==LABELS
    atomic(dest/"sealed.json",outputs)
    save(f"light_{s}_{m}",logs)


@torch.inference_mode()
def grade(s):
    from experiments.v8_panel import maps,score,validate
    init()
    fields=[t for t in maps(s,False) if t[0] in ("compact","separate")]
    for m in MODES:
        for label,buf in reopen(OUTPUT/s/m,LABELS):
            fields.append((m+"__"+label,tuple(gpu(p)for p in parts(buf)),"mix_rgb"))
    rows=score(s,fields)
    validate(s,rows)
    registered={v["arm"]:v for v in read(ROOT/"results/clearance_score.csv")if v["scene"]==s}
    for r in rows[2:]:
        key=r["arm"].rsplit("_",1)[0]
        for k in ("ok10","ok2","miss","close","distant","r3_hit","r7_hit","gained","harmed"):
            assert r[k]==int(registered[key][k]),(key,k,r[k],registered[key][k])
    save("light_score_"+s,rows)


def queue():
    tasks={}
    for s in TUM:
        for m in MODES:
            files = [f"light/{s}/{m}/{a}.bin" for a in LABELS]
            tasks[s+"_"+m]=(set(),"v8_light",["build",s,m],files+[
                f"light/{s}/{m}/sealed.json",f"results/light_{s}_{m}.csv"])
    deps=set(tasks)
    for s in TUM:
        tasks["score_"+s]=(deps,"v8_light",["grade",s],[f"results/light_score_{s}.csv"])
    run("light",tasks,4)
    save("light_cost",[q for s in TUM for m in MODES for q in read(ROOT/f"results/light_{s}_{m}.csv")])
    save("light_score",[q for s in TUM for q in read(ROOT/f"results/light_score_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        {"build":build,"grade":grade}[sys.argv[1]](*sys.argv[2:])
    else:
        queue()
