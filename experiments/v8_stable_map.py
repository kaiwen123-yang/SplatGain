"""Correct all logged solver exceedances without using a single evaluation pixel to choose them."""
import json
import os
import sys
from unittest.mock import patch

import torch

from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v8_store import gpu,parts,init,store,reopen
from experiments.v8_data import LAPS
from experiments.v8_residual_train import SEEDS,load
from experiments.v8_residual_map import HOME,NAMES,CONTROLS,case,edit,light
from splatgain.v8_stable import CheckedSolve
from splatgain import v8_residual as layer

DEST=ROOT/"stable_maps"


def targets(s):
    assert s in LAPS
    source=read(ROOT/"results/residual_write.csv")
    assert all(q["scene"]in LAPS for q in source if int(q["over_limit"]))
    problems={v["arm"]for v in source if v["scene"]==s and int(v["over_limit"])}
    names=problems|{f"odds_{n}"for n in SEEDS}
    assert names<=set(NAMES) and not names.intersection(("separate","shape","identity"))
    return tuple(k for k in NAMES if k in names)


@torch.no_grad()
def build(s):
    init()
    inputs=case(s)
    requested=targets(s)
    out=DEST/s
    out.mkdir(parents=True,exist_ok=False)
    ledger,rows=[],[]
    check=CheckedSolve()
    table={v["arm"]:v for v in read(ROOT/"results/residual_write.csv")if v["scene"]==s}
    for name in requested:
        if name in CONTROLS:
            model=light(load("odds",11))
            mode="live"if name=="repeat"else name
        else:
            kind,n=name.rsplit("_",1)
            model=light(load(kind,int(n)))
            mode="live"
        check.clear()
        with patch.object(layer,"solve",check):
            data,info=edit(name,model,mode,s,inputs)
        assert check.calls==2*int(info["groups"]) and not info["over_limit"]
        assert info["max_error"]<=check.limit
        rows.append(dict(**info,tried=check.calls,retried=check.retried,
                         input_error=table[name]["max_error"],input_over=table[name]["over_limit"],
                         observed_max=float(torch.stack(check.before).max())))
        ledger.append(store(out,name,data,len(inputs[-1])))
    atomic(out/"sealed.json",ledger)
    save("stable_write_"+s,rows)


@torch.inference_mode()
def score(s):
    from experiments import v8_panel
    init()
    control=next(v for v in v8_panel.maps(s,False)if v[0]=="compact")
    original={r["arm"]:r for r in json.loads((HOME/s/"sealed.json").read_text())}
    def original_field(k):
        f=HOME/s/(k+".bin")
        assert sha(f)==original[k]["field"]
        return k,tuple(gpu(q)for q in parts(f.read_bytes())),"mix_rgb"
    fields=[control,original_field("separate")]
    for name,raw in reopen(DEST/s,targets(s)):
        fields.extend([original_field(name),("stable_"+name,tuple(gpu(q)for q in parts(raw)),"mix_rgb")])
    result=v8_panel.score(s,fields)
    v8_panel.validate(s,result)
    old={r["arm"]:r for r in read(ROOT/"results/residual_score.csv")if r["scene"]==s}
    for row in result:
        if row["arm"]in old:
            for col in ("valid","views","lost","sse","ok10","ok2","miss","close","distant","r3_hit","r7_hit"):
                assert int(old[row["arm"]][col])==row[col]
    save("stable_score_"+s,result)


def queue():
    work={}
    for s in LAPS:
        work[s]=(set(),"v8_stable_map",["build",s],
            [f"stable_maps/{s}/{k}.bin"for k in targets(s)]+[
             f"stable_maps/{s}/sealed.json",f"results/stable_write_{s}.csv"])
    deps=set(work)
    for s in LAPS:
        work["read_"+s]=(deps,"v8_stable_map",["score",s],[f"results/stable_score_{s}.csv"])
    run("stable_maps",work,3)
    for k in ("stable_write","stable_score"):
        save(k,[v for s in LAPS for v in read(ROOT/f"results/{k}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        assert sys.argv[2]in LAPS
        {"build":build,"score":score}[sys.argv[1]](sys.argv[2])
