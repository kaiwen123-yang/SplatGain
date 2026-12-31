"""Commit all learned updates before reopening any of the 25 development recordings."""
import json
import os
import sys
from unittest.mock import patch

import torch
from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_condition_data import SCENES
from experiments.v8_contrast_train import RULES,SEEDS,STEPS,HOME as TRAINING,load
from experiments.v8_store import init,store
from experiments.v8_balance import Retry
from experiments import v8_residual_map as previous
from splatgain import v8_residual as solver

HOME=ROOT/"contrast_maps"
INTERVENTIONS=("nobias","transpose","mute","misplace","newonly","oldonly")
PROTOCOL=tuple((seed,kind,"live")for seed in SEEDS for kind in ("parent",*RULES))+tuple(
        (seed,"signed",mode)for seed in SEEDS for mode in INTERVENTIONS)
LABELS=tuple(f"{kind}_{seed}" if mode=="live"else f"{mode}_{seed}"for seed,kind,mode in PROTOCOL)
NAMES=("separate",*LABELS)
COHORTS=tuple(SCENES[i::5]for i in range(5))
assert len(NAMES)==len(set(NAMES))==49 and len(SCENES)==25


def validate():
    assert (ROOT/"receipts/contrast_fit.exit").read_text().strip()=="0"
    ledger=json.loads((ROOT/"receipts/contrast_fit.json").read_text())
    assert not ledger["failed"] and set(ledger["done"])=={f"{s}_{k}"for s in SEEDS for k in RULES}
    for key,stamp in ledger["done"].items():
        path=ROOT/f"receipts/contrast_fit_{key}.json"
        assert sha(path)==stamp
        child=json.loads(path.read_text())
        assert child["exit"]==0
        for name,h in child["outputs"].items():
            assert sha(ROOT/name)==h
        seed,kind=key.split("_",1)
        meta=json.loads((TRAINING/kind/seed/"verified.json").read_text())
        assert meta["step"]==STEPS and meta["params"]==42620266
        assert meta["parent"]==sha(ROOT/f"residual_fit/odds/{seed}/model.pt")


def schedule():
    yield "separate",None,"live"
    cache={}
    for label,(seed,kind,mode)in zip(LABELS,PROTOCOL,strict=True):
        if mode=="live":
            model=previous.light(load("bias",seed,True)if kind=="parent"else load(kind,seed))
            if kind=="signed":
                cache[seed]=model
        else:
            model=cache[seed]
        yield label,model,mode


def edit(arm,model,mode,s,inputs):
    attempt=Retry()
    with patch.object(solver,"solve",attempt):
        data,r=previous.edit(arm,model,mode,s,inputs)
    assert attempt.observed==(0 if model is None else 2*r["groups"])
    assert not r["over_limit"]and r["max_error"]<=.001
    r.update(calls=attempt.observed,retried=attempt.retried,extended=attempt.extended)
    return data,r


@torch.no_grad()
def build(i):
    init()
    scenes=COHORTS[i]
    cases={s:previous.case(s)for s in scenes}
    rows={s:[]for s in scenes}
    ledgers={s:[]for s in scenes}
    for s in scenes:
        (HOME/s).mkdir(exist_ok=False,parents=True)
    for name,net,mode in schedule():
        for s in scenes:
            data,r=edit(name,net,mode,s,cases[s])
            rows[s].append(r)
            ledgers[s].append(store(HOME/s,name,data,len(cases[s][-1])))
        print("written",name,len(scenes),flush=True)
    for s in scenes:
        assert tuple(v["arm"]for v in rows[s])==NAMES
        atomic(HOME/s/"sealed.json",ledgers[s])
        save("contrast_write_"+s,rows[s])


def grade(s):
    def emit(tag,rows):
        assert tag=="residual_score_"+s
        assert tuple(v["arm"]for v in rows)==("compact",*NAMES)
        ref={r["arm"]:r for r in read(ROOT/f"results/residual_score_{s}.csv")}
        for row in rows[:2]:
            for k in ("views","lost","valid","ok2","ok10","close","miss","distant","r3_hit","r7_hit","sse"):
                assert row[k]==int(ref[row["arm"]][k]),(s,k)
        save("contrast_score_"+s,rows)
    with patch.multiple(previous,HOME=HOME,NAMES=NAMES,save=emit):
        previous.grade(s)


def queue():
    validate()
    jobs={}
    for i,scenes in enumerate(COHORTS):
        outputs=[]
        for s in scenes:
            outputs.extend(f"contrast_maps/{s}/{a}.bin"for a in NAMES)
            outputs.extend((f"contrast_maps/{s}/sealed.json",f"results/contrast_write_{s}.csv"))
        jobs[f"write_{i}"]=(set(),"v8_contrast_maps",["build",str(i)],outputs)
    upstream=set(jobs)
    for s in SCENES:
        jobs["read_"+s]=(upstream,"v8_contrast_maps",["grade",s],[f"results/contrast_score_{s}.csv"])
    run("contrast_maps",jobs,5)
    for tag in ("contrast_write","contrast_score"):
        save(tag,[u for s in SCENES for u in read(ROOT/f"results/{tag}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    elif sys.argv[1]=="build":
        build(int(sys.argv[2]))
    elif sys.argv[1]=="grade"and sys.argv[2]in SCENES:
        grade(sys.argv[2])
    else:
        raise ValueError("invalid operation")
