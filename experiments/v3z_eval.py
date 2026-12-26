"""Paired interventions on physical preview and signed feedback after a common camera relinearization."""
from collections import defaultdict
from statistics import mean
import os
from pathlib import Path
import sys
import gzip
import numpy as np
import torch
import cv2
from experiments.v3z_protocol import (PUB,OUT,DEV,CASES,WINDOWS,load,times,actual,entry,policy,assess,
                                       read,publish,digest,BUDGET)
from experiments.v3z_factorial import summarize,MODES
from experiments.v3z_train import SEEDS,KINDS,reproject,restore,signature

METHODS = (*KINDS,"blind","shift","no_cross","no_preview")
ANALYTIC = ("frozen","first_joint","first_sequential","relinearized","sequential","coverage","unlimited")
TRACE = [(a,0) for a in ANALYTIC]+[(a,k) for k in SEEDS for a in METHODS]
TESTS = ("sequential","relinearized","pool","external","blind","shift","no_cross","no_preview")


def agents():
    bank = {}
    for kind in KINDS:
        for k in SEEDS:
            net,r = restore(kind,k)
            bank[kind,k] = net
    return bank


def deploy(state,prop,updated,nextprop,bank,arm,k):
    if arm=="frozen":
        return state,prop,*policy(state,prop,arm)
    if arm in ("first_joint","first_sequential"):
        return state,prop,*policy(state,prop,"joint" if arm=="first_joint" else "uncoupled")
    if arm in ("sequential","relinearized","coverage","unlimited"):
        key = {"sequential":"uncoupled","relinearized":"joint","coverage":"pose_coverage",
               "unlimited":"pose_append"}[arm]
        return updated,nextprop,*policy(updated,nextprop,key)
    kind = arm if arm in KINDS else "attention"
    operator = "none" if arm in KINDS else arm
    camera,action,_ = bank[kind,k](updated,nextprop,intervene=operator)
    return updated,nextprop,camera,action


@torch.inference_mode()
def run(s):
    assert s in DEV
    d = OUT/"controlled"/s
    d.mkdir(parents=True,exist_ok=True)
    data,info = load("smooth",s)
    if (d/"receipt.csv").exists():
        h, = read(d/"receipt.csv")
        assert h["scores"]==digest(d/"records.csv") and h["track"]==info["track"]
        assert h["models"]==digest(PUB/"models.csv") and h["code"]==signature()
        return
    bank = agents()
    rows = []
    for j,t in enumerate(times(data)):
        source,T,meta = actual(data,s,t)
        for case in CASES:
            state,P = entry(data,t,source,T,case)
            updated,Q = reproject(state,P)
            reference = {}
            for arm,k in TRACE:
                st,proposal,camera,a = deploy(state,P,updated,Q,bank,arm,k)
                result = assess(data,t,st,proposal,camera,a)
                for mode in MODES:
                    row,ok = result[mode]
                    if arm=="frozen":
                        reference[mode] = ok
                    base = reference[mode]
                    fix,harm = int((ok&~base).sum()),int((base&~ok).sum())
                    assert int(base.sum())+fix-harm==row["ok10"]
                    assert row["hit"]==row["ok10"]+row["near"]+row["far"]
                    if arm!="unlimited":
                        assert row["old_tiles"]<=BUDGET and row["new_tiles"]<=BUDGET and row["added"]<=25*BUDGET
                    assert all(np.isfinite(float(v)) for v in row.values())
                    rows.append(dict(scene=s,event=t,case=case,arm=arm,seed=k,view=mode,**meta,**row,
                                     restored=fix,damaged=harm))
        print(s,t,j+1,len(rows),flush=True)
    assert len(rows)==WINDOWS*len(CASES)*len(TRACE)*len(MODES)
    publish(d,"records",rows)
    publish(d,"receipt",[dict(**info,rows=len(rows),scores=digest(d/"records.csv"),
                            models=digest(PUB/"models.csv"),code=signature())])


def evaluate(grid,mode,base):
    keys = set(grid[mode])
    def row(a,s,k,c):
        return grid[mode][s,c,a,k if a in METHODS else 0]
    def diffs(name,test):
        return np.array([[[float(row("attention",s,k,c)[name])-float(row(base,s,k,c)[name])
                           for c in test] for k in SEEDS] for s in DEV])
    val = diffs("ok10_pct",CASES)
    clean = diffs("ok10_pct",["clean"])
    edge = diffs("edge10_pct",["clean"]).mean()
    miss = diffs("miss_pct",["clean"]).mean()
    scenes,seeds = val.mean((1,2)),val.mean((0,2))
    support = val.mean()>0. and np.count_nonzero(scenes>0.)>=3 and np.all(seeds>0.)
    guard = edge>=0. and miss<=0.
    return dict(view=mode,ref=base,delta_pp=val.mean(),clean_pp=clean.mean(),edge_pp=edge,miss_pp=miss,
                pos_scenes=int((scenes>0.).sum()),pos_seeds=int((seeds>0.).sum()),min_scene=scenes.min(),
                min_seed=seeds.min(),breadth=int(support),guard=int(guard),passes=int(support and guard),
                **{s:v for s,v in zip(DEV,scenes,strict=True)},
                **{f"seed{k}":v for k,v in zip(SEEDS,seeds,strict=True)})


def collect():
    grouped = defaultdict(list)
    receipts = []
    dst = PUB/"events"
    dst.mkdir(parents=True,exist_ok=True)
    for s in DEV:
        d = OUT/"controlled"/s
        seal, = read(d/"receipt.csv")
        assert seal["scores"]==digest(d/"records.csv") and seal["scene"]==s
        assert seal["models"]==digest(PUB/"models.csv") and seal["code"]==signature()
        rows = read(d/"records.csv")
        assert len(rows)==WINDOWS*len(CASES)*len(TRACE)*2
        expected = set(read(OUT/f"factorial/{s}/records.csv")[0])|{"seed"}
        fingerprints = defaultdict(set)
        for r in rows:
            assert set(r)==expected and r["scene"]==s and r["case"] in CASES and r["view"] in MODES
            assert (r["arm"],int(r["seed"])) in TRACE
            assert len(r["field"])==64 and int(r["field"],16)>=0
            assert all(np.isfinite(float(r[k])) for k in expected-{"scene","case","arm","view","field"})
            fingerprints[r["event"]].add(r["field"])
            grouped[s,r["case"],r["view"],r["arm"],int(r["seed"])].append(r)
        assert len(fingerprints)==WINDOWS and all(len(v)==1 for v in fingerprints.values())
        f = dst/f"reproject_{s}.csv.gz"
        f.write_bytes(gzip.compress((d/"records.csv").read_bytes(),mtime=0))
        assert gzip.decompress(f.read_bytes())==(d/"records.csv").read_bytes()
        receipts.append(seal)
    table,grid = [],defaultdict(dict)
    for (s,case,mode,arm,k),rows in grouped.items():
        assert len({r["event"] for r in rows})==len(rows)==WINDOWS
        stats = summarize(rows)
        grid[mode][s,case,arm,k] = stats
        table.append(dict(scene=s,case=case,view=mode,arm=arm,seed=k,**stats))
    assert len(table)==len(DEV)*len(CASES)*len(MODES)*len(TRACE)
    macro,tests = [],[]
    for mode in MODES:
        for arm in (*ANALYTIC,*METHODS):
            for case in (*CASES,"all_six"):
                rows = [r for r in table if r["view"]==mode and r["arm"]==arm and case in ("all_six",r["case"])]
                assert len(rows)==4*(3 if arm in METHODS else 1)*(len(CASES) if case=="all_six" else 1)
                names = [k for k in stats if k not in ("events","valid")]
                macro.append(dict(view=mode,arm=arm,case=case,**{k:mean(r[k] for r in rows) for k in names}))
        tests.extend(evaluate(grid,mode,ref) for ref in TESTS)
    for name,values in (("controlled",macro),("controlled_receipts",receipts),
                        ("controlled_scene",table),("controlled_tests",tests)):
        publish(PUB,name,values)
    print("main",all(x["passes"] for x in tests if x["view"]=="fixed"),"events",sum(int(x["rows"]) for x in receipts))


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.065)
    if sys.argv[1]=="collect":
        collect()
    else:
        run(sys.argv[1])
