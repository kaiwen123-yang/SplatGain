"""Transfer the public v8 checkpoint to the six additional development recordings."""
from contextlib import contextmanager
import json
import os
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v4_queue import ROOT, atomic, run, sha
from experiments import v7_public, v7_sources, v7_external
from experiments.v8_store import V7, gpu, init, parts, pack, reopen, store
from experiments.v8_refit import load
from splatgain.v8_groups import proposals, pack as packet
from splatgain.v8_witness import evidence
from splatgain.v8_rendered import RenderedEditor
from splatgain.v8_weights import load_weights


SITES = ("bike","wing","fan","2_flowerbouquet","3_structure_texture_far","3_teddy")
DEST = ROOT/"additional"
ARMS = ("input","joint","plain","pool","outer")


@contextmanager
def recorded():
    with patch.multiple(v7_sources,HERE=V7/"fresh",STORED=V7/"new_sources"), \
         patch.object(v7_public,"POOL",V7/"new_tum"), patch.object(v7_external,"OUT",V7/"fresh/comparison"):
        yield


def data(s):
    if s not in SITES:
        raise ValueError("unauthorized development scene")
    with recorded():
        return v7_sources.source(s)


@torch.inference_mode()
def build(s):
    init()
    p=DEST/s
    p.mkdir(exist_ok=False,parents=True)
    tic=perf_counter()
    c,z,k,T,g=data(s)
    item,=[item for item in read(V7/"results/fresh_inputs.csv") if item["scene"]==s]
    assert int(item["writes"])==len(T)
    assert len(T)==int(item["planned"])-(2 if s=="3_teddy" else 0)
    t=gpu(T)
    depth=gpu(np.rint(z.astype("f")*.2).astype("i"),torch.int32)
    color=gpu(c,torch.uint8)
    labels=gpu(np.arange(len(T))>=len(T)//2,torch.long)
    a=gpu(g)
    b=proposals(t,k,depth,color,int(1.65*len(a)))
    ev=evidence(torch.cat([a,b]),t,k,depth,color,labels)
    ea,eb=ev.split([len(a),len(b)])
    batch=packet(a,b,ea,eb,t,k,depth,color)
    torch.cuda.synchronize()
    prep=perf_counter()-tic
    raw=pack(g,b.cpu().numpy())
    records=[store(p,"input",raw,len(raw))]
    clock=[]
    for kind in ARMS[1:]:
        start=perf_counter()
        if kind=="joint":
            manifest,=read(ROOT/"results/inference.csv")
            model=load_weights(RenderedEditor("joint"),ROOT/"release"/manifest["file"],manifest["sha256"]).cuda().eval()
        else:
            model=load(kind,11)
        torch.cuda.synchronize()
        begin=perf_counter()
        fields,counts,_=model((a,b),batch)
        torch.cuda.synchronize()
        done=perf_counter()
        output=pack(*(h.cpu().numpy() for h in fields))
        records.append(store(p,kind,output,len(raw)))
        clock.append(dict(scene=s,arm=kind,writes=len(T),planned=item["planned"],groups=len(batch["x"]),
                          extra=len(b),old=len(a),size=len(raw),source_s=prep,load_s=begin-start,
                          inference_s=done-begin,save_s=perf_counter()-done,peak=torch.cuda.max_memory_allocated()))
        del model,fields,counts
    atomic(p/"sealed.json",records)
    save("additional_write_"+s,clock)


@torch.inference_mode()
def grade(s):
    from experiments import v7_unseal,v8_panel
    from experiments.v3h_render import scene
    init()
    work = DEST/"audit"/s
    (work/"results").mkdir(parents=True,exist_ok=True)
    with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=work),patch.object(v8_panel,"probes",v7_unseal.probes):
        raw = data(s)[-1]
        ext = v7_external.artifact(s)
        base, = [r for r in read(V7/"results/fresh_external.csv") if r["scene"]==s]
        assert sha(ext)==base["field"] and base["valid"]==base["exact"]=="1"
        fields = [("compact",(gpu(raw),),"standard")]
        for a,buf in reopen(DEST/s,ARMS):
            fields.append(("separate" if a=="input" else a,tuple(gpu(g) for g in parts(buf)),"mix_rgb"))
        fields.append(("go",scene(ext),"standard"))
        rows=v8_panel.score(s,fields)
    summary,=[r for r in read(V7/"results/fresh_queries.csv") if r["scene"]==s]
    actual=json.loads((work/"results"/(s+".json")).read_text())
    assert summary["hash"]==actual["hash"]
    frozen={r["arm"]:r for r in read(V7/"results/fresh_scores.csv")if r["scene"]==s}
    for row in rows:
        name=row["arm"]
        if name in ("compact","go"):
            for col in ("views","lost","valid","ok2","ok10","close","distant","miss","sse","obj3_hit","obj7_hit"):
                assert int(frozen[name][col])==row[col],(s,name,col,row[col],frozen[name][col])
        if name!="compact":
            assert row["ok10"]-rows[1]["ok10"]==row["vs_fix"]-row["vs_break"]
    save("additional_score_"+s,rows)


def queue():
    jobs = {}
    for s in SITES:
        outputs = [f"additional/{s}/{k}.bin"for k in ARMS]
        jobs["make_"+s] = (set(),"v8_extra",["build",s],outputs+[
            f"additional/{s}/sealed.json",f"results/additional_write_{s}.csv"])
    before=set(jobs)
    for s in SITES:
        jobs["read_"+s]=(before,"v8_extra",["grade",s],[f"results/additional_score_{s}.csv"])
    run("additional",jobs,3)
    for stage in ("write","score"):
        save("additional_"+stage,[v for s in SITES for v in read(ROOT/f"results/additional_{stage}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s=sys.argv[1:]
        assert s in SITES
        {"build":build,"grade":grade}[task](s)
    else:
        queue()
