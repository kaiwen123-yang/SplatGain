"""Seal shared-input editors for all 25 scenes before any of their evaluation views are opened."""
import json
import os
import sys
from unittest.mock import patch

import torch
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_condition_data import HERE,SCENES
from experiments.v8_condition_color import DEST,colored
from experiments.v8_store import V7,gpu,parts,init,store,reopen
from experiments.v8_refit import load as old_editor, KINDS,SEEDS
from experiments.v8_residual_train import load,METHODS
from experiments.v8_extra import SITES,recorded,data
from experiments.v8_optimize import serialize

HOME=ROOT/"residual_maps"
CONTROLS=("fixed","mute","swap","misplace","independent","transpose","nobias","open",
          "unbounded","longer","repeat","newonly","oldonly")
OLD=tuple(f"prior_{k}_{n}"for n in SEEDS for k in KINDS)
CURRENT=tuple(f"{k}_{n}"for n in SEEDS for k in METHODS)
NAMES=("separate","shape","identity",*OLD,*CURRENT,*CONTROLS)
COHORTS=tuple(SCENES[i::5]for i in range(5))
assert len(NAMES)==len(set(NAMES))==52


def require_models():
    record=json.loads((ROOT/"receipts/residual_fit.json").read_text())
    assert not record["failed"] and set(record["done"])=={f"{n}_{k}"for n in SEEDS for k in METHODS}
    for tag,h in record["done"].items():
        path=ROOT/f"receipts/residual_fit_{tag}.json"
        assert sha(path)==h
        row=json.loads(path.read_text())
        assert row["exit"]==0
        for f,expected in row["outputs"].items():
            assert sha(ROOT/f)==expected


def light(model):
    for layer in model.modules():
        if isinstance(layer,torch.nn.Linear):
            layer.bfloat16()
    return model


def scheduled():
    for arm in ("separate","shape","identity"):
        yield arm,None,"live"
    for n in SEEDS:
        for k in KINDS:
            yield f"prior_{k}_{n}",light(old_editor(k,n)),"live"
    for n in SEEDS:
        for k in METHODS:
            yield f"{k}_{n}",light(load(k,n)),"live"
    model=light(load("odds",11))
    for name in CONTROLS:
        model.solver.steps=14 if name=="longer"else 5
        yield name,model,"live"if name in ("longer","repeat")else name


def case(s):
    pair,packet=colored(s)
    _,raw=next(iter(reopen(DEST/s,("base",))))
    return pair,packet,raw


def edit(arm,model,mode,s,inputs):
    pair,packet,raw=inputs
    stats=dict(stationarity=0.,max_error=0.,over_limit=0,active=0.,saturated=0.,cross=0.)
    if arm=="separate":
        buf=raw
    elif arm=="shape":
        buf=(HERE/s/"input.bin").read_bytes()
    else:
        if arm=="identity":
            fields=pair
        else:
            fields,_,_=model(pair,packet,variant=mode,chunk=12)
            if hasattr(model,"summary"):
                report=model.summary()
                assert len(report)==2*len(packet["x"]) and torch.isfinite(report).all()
                residual,fraction,clipped,bias=report.mean(0).tolist()
                stats=dict(stationarity=residual,max_error=float(report[:,0].max()),
                           over_limit=int((report[:,0]>.001).sum()),active=fraction,saturated=clipped,cross=bias)
        buf=serialize(raw,[g.cpu().numpy()for g in fields])
    after=parts(buf)
    counts={}
    for name,g,v in zip(("old","new"),pair,after,strict=True):
        actual=gpu(v)
        assert torch.equal(g[:,3:7],actual[:,3:7])
        counts[name+"_moved"]=int(((actual[:,:3]-g[:,:3]).norm(dim=1)>.001).sum())
        counts[name+"_shape"]=int((actual[:,7:11]!=g[:,7:11]).any(1).sum())
        counts[name+"_rgb"]=int((actual[:,11:]!=g[:,11:]).any(1).sum())
    assert len(buf)==len(raw)
    return buf,dict(scene=s,arm=arm,groups=len(packet["x"]),size=len(buf),**counts,**stats)


@torch.no_grad()
def build(i):
    init()
    scenes=COHORTS[i]
    cases={s:case(s)for s in scenes}
    ledgers={s:[]for s in scenes}
    records={s:[]for s in scenes}
    for s in scenes:
        (HOME/s).mkdir(parents=True,exist_ok=False)
    for arm,model,mode in scheduled():
        for s in scenes:
            buf,row=edit(arm,model,mode,s,cases[s])
            ledgers[s].append(store(HOME/s,arm,buf,len(cases[s][-1])))
            records[s].append(row)
        print("complete",arm,len(scenes),flush=True)
    for s in scenes:
        assert [v["arm"]for v in ledgers[s]]==list(NAMES)
        atomic(HOME/s/"sealed.json",ledgers[s])
        save("residual_write_"+s,records[s])


@torch.inference_mode()
def grade(s):
    from experiments import v7_unseal,v8_panel
    init()
    if s in SITES:
        control=("compact",(gpu(data(s)[-1]),),"standard")
    else:
        control=next(v for v in v8_panel.maps(s,False)if v[0]=="compact")
    fields=[control]+[(k,tuple(gpu(v)for v in parts(buf)),"mix_rgb")for k,buf in reopen(HOME/s,NAMES)]
    if s in SITES:
        work=HOME/"audit"/s
        (work/"results").mkdir(parents=True,exist_ok=True)
        with recorded(),patch.multiple(v7_unseal,HERE=V7/"fresh",DEST=work),patch.object(v8_panel,"probes",v7_unseal.probes):
            rows=v8_panel.score(s,fields)
        summary,=[r for r in read(V7/"results/fresh_queries.csv")if r["scene"]==s]
        assert summary["hash"]==json.loads((work/"results"/(s+".json")).read_text())["hash"]
        anchor,=[r for r in read(V7/"results/fresh_scores.csv")if r["scene"]==s and r["arm"]=="compact"]
        for k in ("views","lost","valid","ok2","ok10","close","miss","distant","sse","obj3_hit","obj7_hit"):
            assert int(anchor[k])==rows[0][k]
    else:
        rows=v8_panel.score(s,fields)
        v8_panel.validate(s,rows)
    for r in rows[1:]:
        assert r["ok10"]-rows[1]["ok10"]==r["vs_fix"]-r["vs_break"]
    save("residual_score_"+s,rows)


def queue():
    require_models()
    jobs={}
    for i,scenes in enumerate(COHORTS):
        files=[]
        for s in scenes:
            files.extend(f"residual_maps/{s}/{k}.bin" for k in NAMES)
            files.extend([f"residual_maps/{s}/sealed.json",f"results/residual_write_{s}.csv"])
        jobs[f"build_{i}"]=(set(),"v8_residual_map",["build",str(i)],files)
    deps=set(jobs)
    for s in SCENES:
        jobs["read_"+s]=(deps,"v8_residual_map",["grade",s],[f"results/residual_score_{s}.csv"])
    run("residual_maps",jobs,5)
    for name in ("residual_write","residual_score"):
        save(name,[v for s in SCENES for v in read(ROOT/f"results/{name}_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="build":
        build(int(sys.argv[2]))
    elif sys.argv[1]=="grade" and sys.argv[2]in SCENES:
        grade(sys.argv[2])
    else:
        raise ValueError("unexpected phase")
