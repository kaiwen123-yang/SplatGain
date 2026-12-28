"""Crossed three-seed matched training, all-map freeze, paired readouts."""
import os
import json
import sys
from contextlib import contextmanager
from unittest.mock import patch
import torch
from experiments.v4_queue import ROOT,atomic,sha,run
from experiments.v4_sources import read,preload
from experiments.v4_controls import save
from experiments.v5_data import DEV,PRIVATE
from experiments.v5_fit import SEEDS
from experiments import v5_fit as fit,v5_score as evaluation
from experiments.v5_second import compact
from experiments.v5_delivery import predict
from experiments.v6_data import packet,DEST
from splatgain.v6_relation import KINDS,MODES,RelationUpdate

OUT=ROOT/"model"
MAPS=ROOT/"maps"
ARMS=tuple(f"{k}_{j}" for j in SEEDS for k in KINDS)+tuple(f"{k}_11" for k in MODES[1:])


@contextmanager
def setup():
    with patch.multiple(fit,LayerUpdate=RelationUpdate,KINDS=KINDS,FITS=OUT,packet=packet):
        yield


def verify():
    summary=[]
    for i in SEEDS:
        prior=None
        for k in KINDS:
            d=fit.directory(k,i)
            r=json.loads((d/"receipt.json").read_text())
            history=read(d/"curve.csv")
            order=[(q["step"],q["epoch"],q["packet"])for q in history]
            if prior is None:
                prior=(order,r["prior"])
            assert prior==(order,r["prior"]) and len(history)==216
            assert r["parameters"]==RelationUpdate.parameter_count and min(r["trunk_change"],r["head_change"])>0
            assert r["weights"]==sha(d/"net.pt") and r["curve"]==sha(d/"curve.csv")
            checkpoint=torch.load(d/"state.pt",weights_only=True,mmap=True,map_location="cpu")
            assert all(int(x["step"])==216 for x in checkpoint["optim"]["state"].values())
            summary.append(r)
    assert len({r["weights"]for r in summary})==len(KINDS)*3
    save("training",summary)


@torch.inference_mode()
def build(s):
    d=MAPS/s
    d.mkdir(exist_ok=True,parents=True)
    b=packet(s)
    rows=[]
    for i in SEEDS:
        for kind in KINDS:
            net,h=fit.restore(kind,i)
            for switch in (MODES if (i,kind)==(11,"aligned") else ("on",)):
                field,x,u,head=predict(b,net,switch)
                name=f"{kind if switch=='on' else switch}_{i}"
                assert field.isfinite().all() and (x[0]==0).all()
                q=compact(d,name,field,x,head,h,b)
                rows.append(dict(scene=s,bank=sha(DEST/s/"seal.json"),writes=len(x),**q))
                print(s,name,q["births"],q["modified"],round(q["translation_mm"],4))
            del net
    order={q["arm"]:q for q in rows}
    assert set(ARMS)==set(order)
    assert order["retain_11"]["modified"]==0
    assert order["freeze_11"]["translation_mm"]==0
    atomic(d/"sealed.json",[order[a] for a in ARMS])


def score(s):
    with patch.multiple(evaluation,MAPS=MAPS,ARMS=ARMS,ALL=("compact",*ARMS)):
        evaluation.score(s)
    control=read(ROOT/"results"/("panel_"+s+".csv"))[0]
    from pathlib import Path
    base=read(Path(os.environ["SG_V5"])/"competitive/results"/("panel_"+s+".csv"))[0]
    assert all(control[k]==base[k] for k in ("views","lost","valid","ok10","sse","r3_n","r7_n"))


def queue():
    assert not json.loads((ROOT/"receipts/evidence.json").read_text())["failed"]
    jobs={"pilot":(set(),"v6_main",["pilot"],["receipts/pilot.json"])}
    for i in SEEDS:
        for k in KINDS:
            d=f"model/{k}_{i}/"
            jobs[f"{i}_{k}"]=({"pilot"},"v6_main",["fit",k,str(i)],[d+"receipt.json",d+"net.pt"])
    jobs["summary"]=(set(jobs),"v6_main",["summary"],["results/training.csv"])
    for s in DEV:
        jobs["build_"+s]=({"summary"},"v6_main",["build",s],["maps/"+s+"/sealed.json"])
    done=set(jobs)
    for s in DEV:
        jobs["score_"+s]=(done,"v6_main",["score",s],["results/panel_"+s+".csv"])
    run("main6",jobs,5)
    tables=[]; maps=[]
    for s in DEV:
        group=json.loads((MAPS/s/"sealed.json").read_text())
        assert all(sha(MAPS/s/(r["arm"]+".sgx"))==r["field"] for r in group)
        if s not in PRIVATE:
            maps+=group
        tables+=read(ROOT/"results"/("panel_"+s+".csv"))
    save("maps",maps)
    save("scores",tables)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if sys.argv[1:]:
        cmd=sys.argv[1]
        with setup():
            if cmd in ("fit","pilot","build"):
                torch.cuda.set_per_process_memory_fraction(.16)
            if cmd in ("fit","pilot"):
                preload()
                if cmd=="pilot":
                    fit.pilot()
                else:
                    fit.train(sys.argv[2],int(sys.argv[3]))
            elif cmd=="summary":
                verify()
            else:
                {"build":build,"score":score}[cmd](sys.argv[2])
    else:
        queue()
