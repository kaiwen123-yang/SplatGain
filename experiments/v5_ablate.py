"""Separate context mixing, registration response and the correct location of feedback."""
import os
import sys
import json
from contextlib import contextmanager
from unittest.mock import patch

from experiments.v5_data import DEV,PRIVATE
from experiments.v5_fit import SEEDS
from experiments import v5_score as evaluate,v5_fit as fit,v5_second as previous
from experiments import v4_controls as controls
from experiments.v5_delivery import predict
from experiments.v4_queue import ROOT,sha,run,atomic
from experiments.v4_sources import read
from splatgain.v5_compete import WitnessUpdate
import torch

ALT=("poolplain","misplaced","local")
ARMS=tuple(f"{k}_{j}" for j in SEEDS for k in ALT)
HOME=ROOT/"ablate"


class Control(WitnessUpdate):
    def __init__(self,kind):
        if kind not in ALT:
            raise ValueError(kind)
        super().__init__("pool" if kind=="poolplain" else "joint")
        self.kind="plain" if kind=="poolplain" else "joint"
        self.fixed_inner=kind=="local"
        self.misplaced=kind=="misplaced"

    def forward(self,b,switch="on"):
        return super().forward(b,"shift" if self.misplaced else switch)


@contextmanager
def setup():
    with patch.multiple(fit,KINDS=ALT,LayerUpdate=Control,FITS=HOME/"trained",ROOT=HOME,packet=previous.attach),\
         patch.object(controls,"ROOT",HOME):
        yield


@torch.inference_mode()
def build(s):
    torch.cuda.set_per_process_memory_fraction(.155)
    dest=HOME/"maps"/s
    dest.mkdir(parents=True,exist_ok=True)
    b=previous.attach(s)
    rows=[]
    old=json.loads((ROOT/"competitive/maps"/s/"sealed.json").read_text())[0]
    for a in ARMS:
        k,j=a.split("_")
        net,w=fit.restore(k,int(j))
        g,x,u,r=predict(b,net,"on")
        row=previous.compact(dest,a,g,x,r,w,b)
        rows.append(dict(scene=s,bank=old["bank"],writes=len(x),**row))
        del net
    assert old["bank"]==sha(ROOT/"packets"/s/"seal.json") and len(rows)==9
    atomic(dest/"sealed.json",rows)
    print(s,len(rows))


def score(s):
    with patch.multiple(evaluate,MAPS=HOME/"maps",ARMS=ARMS,ALL=("compact",*ARMS)):
        evaluate.score(s)
    old=read(ROOT/"competitive/results"/("panel_"+s+".csv"))[0]
    base=read(HOME/"results"/("panel_"+s+".csv"))[0]
    for k in ("views","valid","ok10","ok2","r3_hit","r7_hit","sse","lost"):
        assert old[k]==base[k],(s,k)


def summary():
    prior=read(ROOT/"competitive/results/training.csv")
    rows=[]
    for j in SEEDS:
        ref,=[q for q in prior if q["kind"]=="joint" and int(q["seed"])==j]
        old=read(ROOT/f"competitive/trained/joint_{j}/curve.csv")
        for k in ALT:
            d=fit.directory(k,j)
            rec=json.loads((d/"receipt.json").read_text())
            assert rec["prior"]==ref["prior"] and rec["parameters"]==int(ref["parameters"])
            history=read(d/"curve.csv")
            assert sha(d/"curve.csv")==rec["curve"] and sha(d/"net.pt")==rec["weights"]
            assert all(x[key]==y[key] for x,y in zip(old,history,strict=True)for key in ("step","epoch","packet"))
            assert len(history)==216 and min(rec["head_change"],rec["trunk_change"])>0
            rows.append(rec)
    assert len({q["weights"] for q in rows})==9
    controls.save("training",rows)


def queue():
    assert not json.loads((ROOT/"receipts/second.json").read_text())["failed"]
    for p in ("receipts","results"):
        (HOME/p).mkdir(parents=True,exist_ok=True)
    plan={"a":(set(),"v5_ablate",["pilot"],["ablate/receipts/pilot.json"])}
    for k in ALT:
        for j in SEEDS:
            d=f"ablate/trained/{k}_{j}/"
            plan[k+str(j)]=({"a"},"v5_ablate",["fit",k,str(j)],[d+"receipt.json",d+"net.pt"])
    plan["summary"]=(set(plan),"v5_ablate",["summary"],["ablate/results/training.csv"])
    for s in DEV:
        plan["build_"+s]=({"summary"},"v5_ablate",["build",s],["ablate/maps/"+s+"/sealed.json"])
    done=set(plan)
    for s in DEV:
        plan["check_"+s]=(done,"v5_ablate",["score",s],["ablate/results/panel_"+s+".csv"])
    run("ablate",plan,5)
    allmaps=[]
    scores=[]
    for s in DEV:
        items=json.loads((HOME/"maps"/s/"sealed.json").read_text())
        assert all(sha(HOME/"maps"/s/(r["arm"]+".sgx"))==r["field"]for r in items)
        if s not in PRIVATE:
            allmaps+=items
        scores+=read(HOME/"results"/("panel_"+s+".csv"))
    with setup():
        controls.save("maps",allmaps)
        controls.save("scores",scores)


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if len(sys.argv)==1:
        queue()
    else:
        with setup():
            cmd=sys.argv[1]
            if cmd in ("pilot","fit"):
                fit.preload()
                torch.cuda.set_per_process_memory_fraction(.16)
                if cmd=="pilot":
                    fit.pilot()
                else:
                    fit.train(sys.argv[2],int(sys.argv[3]))
            elif cmd=="summary":
                summary()
            else:
                {"build":build,"score":score}[cmd](sys.argv[2])
