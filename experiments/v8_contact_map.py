"""Matched object readouts. Build without any object masks or transferred supervision."""
import os
import sys
from time import perf_counter
from unittest.mock import patch

import torch

from experiments.v4_controls import save
from experiments.v4_queue import run, atomic, ROOT
from experiments.v4_sources import read
from experiments.v8_contact_data import load, CHECK, VALID, source, queries, stream
from experiments.v8_contact_train import restore, KINDS, SEEDS, queue as fit
from experiments.v8_store import init, gpu, store, reopen, V7
from experiments.v8_table import open_field
from experiments.v8_refit_fields import encode_pair
from splatgain.v8_groups import pack
from splatgain.v8_witness import evidence


HOME = ROOT/"contact_maps"
SAME = tuple(f"{k}_{n}" for n in SEEDS for k in KINDS)
PROBES = ("nobias","mute","fixed","independent","swap","misplace","newonly","oldonly")
WIDER = ("joint","plain","outer","pool")
NAMES = (*SAME, *PROBES, *(k+"_wide" for k in WIDER))


def sensors(s):
    if s not in CHECK:
        raise ValueError("only previously named development cases")
    return source(s)[0] if s in VALID else stream(s)


def wide(s, pair):
    t,k,z,rgb = sensors(s)
    halves = (torch.arange(len(t),device=t.device)>=len(t)//2).long()
    ids, = torch.where(pair[1][:,10]>0.)
    a,b = pair[0],pair[1][ids]
    both = evidence(torch.cat([a,b]),t,k,z,rgb,halves)
    ea,eb = both.split([len(a),len(b)])
    feat = pack(a,b,ea,eb,t,k,z,rgb,tile=4)
    feat["ids"][...,1] = ids[feat["ids"][...,1]]
    return feat


@torch.inference_mode()
def write(s):
    init()
    data,pair,packet,y = load(s)
    assert y is None
    start = perf_counter()
    larger = wide(s,pair)
    torch.cuda.synchronize()
    widen_time = perf_counter()-start
    fields, ledger = [],[]
    dest = HOME/s
    dest.mkdir(exist_ok=False,parents=True)
    model0 = {}
    for a in NAMES:
        kind = a.rsplit("_",1)[0]
        task, batch = "live", packet
        t = perf_counter()
        if a in SAME:
            k,seed = a.rsplit("_",1)
            model = restore(k,int(seed))
            if seed=="11" and k in WIDER:
                model0[k]=model
        elif a in PROBES:
            task,model = a,model0["joint"]
        else:
            batch,model = larger,model0[kind]
        torch.cuda.synchronize()
        begin = perf_counter()
        edited, cnt, _ = model(pair,batch,task)
        torch.cuda.synchronize()
        stop = perf_counter()
        output, n, m = encode_pair(data,edited,cnt)
        if a == "newonly":
            assert n==0
        if a == "oldonly":
            assert m==0
        fields.append(store(dest,a,output,len(data)))
        mid = len(cnt[1])//2
        ledger.append(dict(scene=s,arm=a,size=len(output),old=n,extra=m,groups=len(batch["x"]),
                           front_seen=int((cnt[1][:mid]>0).sum()),rear_seen=int((cnt[1][mid:]>0).sum()),
                           wider_s=widen_time if batch is larger else 0.,load_s=begin-t,
                           infer_s=stop-begin,pack_s=perf_counter()-stop,
                           allocated=torch.cuda.max_memory_allocated()))
    atomic(dest/"sealed.json",fields)
    save("contact_write_"+s,ledger)


@torch.inference_mode()
def evaluate(s):
    from experiments import v8_panel
    from experiments.v5_packets import inputs
    init()
    data, pair,_,_ = load(s)
    initial = source(s)[1] if s in VALID else inputs(V7/"inputs"/s)[-1]
    fields = [("compact",(gpu(initial),),"standard"), ("separate",open_field(data),"near")]
    fields += [(a,open_field(raw),"near")for a,raw in reopen(HOME/s,NAMES)]
    reader = queries if s in VALID else v8_panel.probes
    with patch.object(v8_panel,"probes",reader):
        rows = v8_panel.score(s,fields)
    prev = read(ROOT/("results/support_read.csv" if s in VALID else "results/plane_map.csv"))
    for i,anchor in enumerate(("compact","outline24_near")):
        ref, = [v for v in prev if v["scene"]==s and v["arm"]==anchor]
        for k in ("ok10","ok2","miss","valid","sse","obj3_n","obj3_hit","obj7_n","obj7_hit","close","distant"):
            assert int(ref[k])==rows[i][k],(s,k,ref[k],rows[i][k])
    for r in rows[2:]:
        assert r["ok10"]-rows[1]["ok10"]==r["vs_fix"]-r["vs_break"]
    save("contact_read_"+s,rows)


def queue():
    fit()
    jobs = {}
    for s in CHECK:
        files = [f"contact_maps/{s}/{k}.bin"for k in NAMES]
        jobs["write_"+s] = (set(),"v8_contact_map",["write",s],
                             files+[f"contact_maps/{s}/sealed.json",f"results/contact_write_{s}.csv"])
    before=set(jobs)
    for s in CHECK:
        jobs["read_"+s] = (before,"v8_contact_map",["score",s],[f"results/contact_read_{s}.csv"])
    run("contact_maps",jobs,4)
    for phase in ("write","read"):
        save("contact_"+phase,[v for s in CHECK for v in read(ROOT/f"results/contact_{phase}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task, sample = sys.argv[1:]
        if sample not in CHECK:
            raise ValueError("unexpected input")
        {"write":write,"score":evaluate}[task](sample)
    else:
        queue()
