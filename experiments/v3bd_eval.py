"""Matched full-field interventions on newly split observation equations."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import sys
import time
import torch
import cv2
from experiments import v3aq_delivery as previous
from experiments.v3bd_fit import ROOT as WORK,OUT,KINDS,SEEDS,restore,read,publish,digest
from experiments.v3bd_data import form,tensor_id
from splatgain.v3bd_network import EXTRA
from splatgain.v3bd_predict import choose,fraction

ROOT=WORK/"delivery"
SOURCES=("prior_joint","prior_outside","prior_plain","prior_pool")
PHYSICS=("base","ordered_fit","continuous","finite_seq","finite","predicted","predicted_zero","predicted_all")
LEARNING=(*KINDS,*EXTRA,*SOURCES)
ARMS=PHYSICS+tuple(f"{a}_{k}" for k in SEEDS for a in LEARNING)
assert len(set(ARMS))==len(ARMS)==65


def conditions():
    for p in PHYSICS:
        yield p,0,p
    for seed in SEEDS:
        for task in LEARNING:
            yield task,seed,f"{task}_{seed}"


@torch.no_grad()
def build(mode,s):
    d=ROOT/mode/s
    parent=previous.TRACKS[mode]/"external"/s
    before,=read(parent/"verified.csv")
    raw,meta=previous.ingest(parent/"mav0")
    assert meta["sensor"]==before["sensor"] and int(before["writes"])==meta["writes"]
    torch.cuda.synchronize()
    start=time.monotonic()
    src,board,features,transfer,err=form(previous.sensors(raw))
    meta.update(mode=mode,scene=s,track=before["track"],field=tensor_id(src.field),
                candidates=tensor_id(src.owner),features=tensor_id(features),factors=digest(previous.LIB),
                operator=digest(Path(__file__)),relative_error=err)
    torch.cuda.synchronize()
    meta["setup_s"]=time.monotonic()-start
    records=[]
    joint=None
    for key,seed,arm in conditions():
        stamp=""
        net=None
        if key in SOURCES:
            name=key.removeprefix("prior_")
            net,stamp=previous.restore(name if name in previous.KIND else "joint",seed)
        elif seed:
            if key=="joint":
                joint=restore(key,seed)
            net,stamp=restore(key,seed) if key in KINDS and key!="joint" else joint
        torch.cuda.synchronize()
        start=time.monotonic()
        chosen=""
        if key.startswith("predicted"):
            choice={"predicted":"adaptive","predicted_zero":"zero","predicted_all":"all"}[key]
            x,u,t=choose(board,transfer,choice)
            chosen=float(t)
        elif not seed:
            x,u=previous.decide(src,board,features,"sequential" if key=="ordered_fit" else key,None)
        elif key in SOURCES:
            x,u=previous.decide(src,board,features,name,net)
        else:
            policy="none" if key in KINDS else key
            with torch.autocast("cuda",torch.bfloat16):
                x,u,aux=net(board,transfer,features,temperature=.4,hard=True,intervention=policy)
            if policy!="stationary":
                chosen=float(aux["fraction"])
        torch.cuda.synchronize()
        stage=time.monotonic()
        check=float(fraction(transfer,u))
        result=previous.finish(src,x,u,raw,d/arm)
        torch.cuda.synchronize()
        rows=dict(**meta,**result,arm=arm,method=key,seed=seed,model=stamp,decide_s=stage-start,
                  refine_s=time.monotonic()-stage,used=chosen,forecast=check,
                  peak_bytes=torch.cuda.max_memory_allocated())
        records.append(rows)
        del net
        print(mode,s,arm,round(check,5),result["born"],round(result["shift_mm"],4),flush=True)
    publish(d,"sealed",records)


def freeze():
    fields=[]
    own={(r["kind"],int(r["seed"])):r["final"] for r in read(OUT/"models.csv")}
    other={(r["kind"],int(r["seed"])):r["final"] for r in read(previous.TRAIN/"models.csv")}
    assert len(own)==18 and len(other)==12
    for mode,total in (("raw",418),("fixed",399)):
        for s in previous.DEV:
            d=ROOT/mode/s
            rows=read(d/"sealed.csv")
            assert tuple(r["arm"] for r in rows)==ARMS
            assert all(len({r[k] for r in rows})==1 for k in
                ("sensor","camera","track","field","candidates","features","points","bytes","operator"))
            for r in rows:
                assert r["applied"]==r["optical_cameras"]
                assert digest(d/r["arm"]/"updated.npy")==r["submitted"]
                assert digest(d/r["arm"]/"field.sg16")==r["map_id"]
                assert r["operator"]==digest(Path(__file__))
                if r["model"]:
                    kind=r["method"].removeprefix("prior_")
                    bank=other if r["method"] in SOURCES else own
                    seed=int(r["seed"])
                    assert r["model"]==bank.get((kind,seed),bank["joint",seed])
            index={r["arm"]:r for r in rows}
            for seed in SEEDS:
                active=[index[f"{name}_{seed}"] for name in ("joint","stop","complete","stationary")]
                assert len({r["assignment"] for r in active})==1
                assert [float(r["used"]) for r in active[1:3]]==[0.,1.]
            fields+=rows
        assert sum(int(r["writes"]) for r in fields if r["mode"]==mode)==total*len(ARMS)
    publish(OUT,"maps",fields)
    print(len(fields),"sealed deliveries",flush=True)


@contextmanager
def scope():
    with patch.multiple(previous,ROOT=ROOT,OUT=OUT,PHYSICS=PHYSICS,LEARNING=LEARNING,
                        ARMS=ARMS,freeze=freeze):
        yield


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    task,*args=sys.argv[1:]
    if task=="freeze":
        freeze()
    elif task=="collect":
        with scope():
            previous.collect()
    else:
        mode,s=args
        assert mode in previous.TRACKS and s in previous.DEV
        if task=="build":
            torch.cuda.set_per_process_memory_fraction(.18)
            build(mode,s)
        elif task=="score":
            torch.cuda.set_per_process_memory_fraction(.075)
            with scope():
                previous.score(mode,s)
        else:
            raise ValueError(task)
