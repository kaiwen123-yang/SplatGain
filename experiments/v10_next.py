"""Finite dependencies. Only training-set interventions can vote on trainability."""
from pathlib import Path
import json
import subprocess
import csv
from experiments.v10_protocol import CASES, SEEDS, acceptance, digest, record
from experiments.v10_queue import await_stages, checked, launch

PACKS=("P0","P1","P2")
FITS=tuple("E"+str(seed)for seed in SEEDS)
NEED=tuple(CASES)+PACKS


def check_fit(root):
    rows=[]
    for stage in PACKS:
        with (root/stage/"opportunity.csv").open() as f:
            chunk=list(csv.DictReader(f))
        assert len(chunk)==22
        for v in chunk:
            assert v["window"].startswith("fit"+stage[-1]+"_")
            if int(v["window"].split("_")[1])<20:
                rows.append({k:x if k=="window" else int(x)for k,x in v.items()})
    assert {v["window"]for v in rows}=={f"fit{i}_{j:02d}"for i in range(3)for j in range(20)}
    for v in rows:
        for prefix in ("analytic","oracle"):
            good=(v[prefix+"_gain"]>v[prefix+"_harm"] and v[prefix+"_ok2"]>=0
                  and v[prefix+"_near"]==0 and v[prefix+"_miss"]<=0 and
                  v[prefix+"_r3"]>=0 and v[prefix+"_r7"]>=0 and
                  v[prefix+"_r3"]+v[prefix+"_r7"]>0)
            if prefix=="analytic":
                baseline=good
            else:
                assert v["feasible"]==int(good)
        better=(v["oracle_gain"]-v["oracle_harm"]>v["analytic_gain"]-v["analytic_harm"]
                and v["oracle_r3"]+v["oracle_r7"]>=v["analytic_r3"]+v["analytic_r7"])
        assert v["missed"]==int(not baseline or better)
    go,n=acceptance(rows)
    return dict(train=go,windows=len(rows),opportunities=n,
                sources=len({v["window"].split("_")[0]for v in rows if v["missed"] and v["feasible"]}))


def approved(root):
    checked(root,"Gate")
    report=json.loads((root/"Gate"/"decision.json").read_text())
    for stage in NEED:
        assert report["parents"][stage]==digest(root/"status"/(stage+".json"))
    assert report["check"]==check_fit(root)
    return report["check"]["train"]


def dispatch(name,root):
    if name in PACKS:
        from experiments.v10_opportunity import prepare
        prepare(root,int(name[1:]))
    elif name=="Gate":
        await_stages(root,NEED)
        report=check_fit(root)
        (root/name).mkdir()
        record(root/name/"decision.json",dict(check=report,
                parents={p:digest(root/"status"/(p+".json"))for p in NEED}))
        print(report,flush=True)
    elif name in FITS:
        await_stages(root,("Gate",))
        if not approved(root):
            (root/name).mkdir()
            record(root/name/"skip.json",dict(reason="insufficient fitting opportunities"))
            print("skipped by the physical gate",flush=True)
            return
        from experiments.v10_fit import train_seed
        train_seed(root,int(name[1:]))
    elif name in ("Maps","Read"):
        await_stages(root,FITS if name=="Maps" else ("Maps",))
        if not approved(root):
            (root/name).mkdir()
            record(root/name/"skip.json",dict(reason="gate closed"))
            return
        from experiments.v10_deliver import deliver, grade
        (deliver if name=="Maps" else grade)(root)
    else:
        raise ValueError("unknown successor")


def start_packets(root):
    for name in PACKS:
        launch(root,name)


def follow(root):
    for module in ("v10_fit","v10_deliver"):
        assert (Path("experiments")/(module+".py")).is_file()
    # A completed receipt is immutable. Never silently repeat a failed stage.
    names=PACKS+("Gate",)+FITS+("Maps","Read")
    for name in (*CASES,*names):
        if (root/"status"/(name+".json")).exists():
            checked(root,name)
            continue
        if not subprocess.call(["tmux","has-session","-t","="+root.name+"_"+name],
                               stderr=subprocess.DEVNULL):
            continue
        if name in CASES:
            raise RuntimeError("expected all four map jobs first")
        launch(root,name)
