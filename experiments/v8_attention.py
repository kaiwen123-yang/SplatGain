"""Trace the signed influence into actual attention probabilities and the quantized final field."""
import os
import sys
import json
from unittest.mock import patch

import numpy as np
import torch

from experiments.v4_queue import ROOT,run,atomic
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import V7,parts,store,reopen,init,gpu
from experiments.v8_residual_map import case,edit,light,load,SEEDS,SCENES,HOME as REF,require_models
from experiments.v8_extra import SITES,recorded,data
from experiments.v8_ray_compare import sealed
from splatgain.v8_attention import VARIANTS,intervene,collapse

HOME=ROOT/"attention"
ARMS=tuple(f"{k}_{n}"for n in SEEDS for k in VARIANTS)


def differences(before,after):
    masks=[np.any(x!=y,axis=1) for x,y in zip(parts(before),parts(after),strict=True)]
    return int(masks[0].sum()),int(masks[1].sum())


@torch.no_grad()
def build(s,publish=True):
    init()
    assert s in SCENES
    example=case(s)
    out=HOME/s
    if publish:
        out.mkdir(exist_ok=False,parents=True)
    ledger=[]
    report=[]
    diagnostics=[]
    for n in SEEDS:
        net=light(load("odds",n))
        baseline=None
        prior=sealed(REF/s,f"odds_{n}")
        for k in VARIANTS:
            arm=f"{k}_{n}"
            with intervene(net,k,diagnose=k=="live")as rec:
                buf,info=edit(arm,net,"live",s,example)
            if k=="live":
                baseline=buf
                for level,items in rec.items():
                    d=collapse(items)
                    assert d["rows"]==int(info["groups"])*12*64
                    assert d["elements"]==d["rows"]*64
                    diagnostics.append(dict(scene=s,seed=n,stage=level+1,**d))
            old,new=differences(baseline,buf)
            old_prior,new_prior=differences(prior,buf)
            report.append(dict(**info,prior_old=old_prior,prior_new=new_prior,
                               previous_old=old,previous_new=new))
            if publish:
                ledger.append(store(out,arm,buf,len(prior)))
        print(s,n,diagnostics[-1]["rows"],old_prior+new_prior,flush=True)
    if publish:
        atomic(out/"sealed.json",ledger)
        save("attention_"+s,report)
        save("attention_rows_"+s,diagnostics)
    return report,diagnostics


@torch.inference_mode()
def grade(s):
    from experiments import v8_panel,v7_unseal
    init()
    ref={r["arm"]:r for r in read(ROOT/"results/residual_score.csv")if r["scene"]==s}
    if s in SITES:
        compact=("compact",(gpu(data(s)[-1]),),"standard")
    else:
        compact=next(v for v in v8_panel.maps(s,False)if v[0]=="compact")
    start=sealed(REF/s,"separate")
    fields=[compact,("separate",tuple(gpu(g) for g in parts(start)),"mix_rgb")]
    for k,buf in reopen(HOME/s,ARMS):
        fields.append((k,tuple(gpu(g)for g in parts(buf)),"mix_rgb"))
    if s in SITES:
        audit=HOME/s/"audit"
        (audit/"results").mkdir(parents=True,exist_ok=False)
        with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=audit),patch.object(v8_panel,"probes",v7_unseal.probes):
            rows=v8_panel.score(s,fields)
        summary,=[v for v in read(V7/"results/fresh_queries.csv") if v["scene"]==s]
        assert summary["hash"]==json.loads((audit/"results"/(s+".json")).read_text())["hash"]
    else:
        rows=v8_panel.score(s,fields)
        v8_panel.validate(s,rows)
    for row in rows[:2]:
        assert all(int(ref[row["arm"]][k])==row[k]for k in
                   ("valid","ok2","ok10","close","distant","miss","r3_hit","r7_hit","sse"))
    save("attention_score_"+s,rows)


def queue():
    require_models()
    jobs={}
    for s in SCENES:
        files=[f"attention/{s}/{x}" for x in ("sealed.json",*(k+".bin" for k in ARMS))]
        jobs["make_"+s]=(set(),"v8_attention",["make",s],files+[f"results/attention_{s}.csv",f"results/attention_rows_{s}.csv"])
    deps=set(jobs)
    for s in SCENES:
        jobs["read_"+s]=(deps,"v8_attention",["read",s],[f"results/attention_score_{s}.csv"])
    run("attention",jobs,4)
    for tag in ("attention","attention_score","attention_rows"):
        save(tag,[v for s in SCENES for v in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        cmd,s=sys.argv[1:]
        assert s in SCENES
        {"make":build,"read":grade}[cmd](s)
