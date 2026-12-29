"""Reconcile writer-only inputs, training-only effects and both actual map protocols."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,PANEL,COR,TUM,SCAN,TRIALS,maps,read,sha,verify_group
from experiments.v7_compare import MIX,assay
from experiments.v7_audit_choice import train,causes

MAIN=tuple(f"{k}_{j}" for j in TRIALS for k in MIX)
SMALL=tuple(f"point_{j}"for j in TRIALS)
PRICED=tuple("decline random geometry smooth cause residual amount permute fixed mute uniform shuffled_11 unlabelled_11".split())+SMALL+MAIN
DECISION=MAIN+SMALL+tuple("static feedback half open cause sparse mild mute fixed permute neutral unlabelled_11 shuffled_11 without held zero analytic".split())


def offers(d,root):
    data=read(d/"offers.csv")
    assert len(data)==len({(t["scene"],t["mode"],t["variant"])for t in data})==600
    assert {(t["scene"],t["mode"],t["variant"])for t in data}=={
         (q["scene"],q["start"],q["variant"])for q in read(d/"actions.csv")}
    if root:
        verify_group(root,"offers",6)
        verify_group(root,"small",3)
    count=0
    for t in data:
        s,m,v=(t[k]for k in ("scene","mode","variant"))
        training=s not in PANEL
        assert (t["target"]!="none")==training
        if training:
            assert t["writes"]=="12" and m=="direct"
            count+=1
        if root:
            p=root/"offers"/m/v/s
            assert sha(p/"write.pt")==t["observed"] and sha(root/"neighbors"/m/v/s/"seal.json")==t["bank"]
            assert (p/"teach.pt").exists()==training
            if training:
                assert sha(p/"teach.pt")==t["target"]
    assert count==504
    if root:
        for s in COR:
            for m in ("direct","prior"):
                p=root/"offers"/m/"real"/s
                assert json.loads((p/"seal.json").read_text())["target"]=="none"and not (p/"teach.pt").exists()
    local=read(d/"value_point.csv")
    assert len(local)==3 and {int(q["seed"])for q in local}==set(TRIALS)
    sched={q["seed"]:q["schedule"] for q in read(d/"material_training.csv")}
    for r in local:
        j=r["seed"]
        assert r["parameters"]=="103310"and r["steps"]=="648"and r["schedule"]==sched[j]
        if root:
            import torch
            p=root/"value"/"point"/j
            assert sha(p/"net.pt")==r["weights"]and sha(p/"state.pt")==r["state"]
            net,state=[torch.load(p/name,map_location="cpu",mmap=True,weights_only=True)for name in ("net.pt","state.pt")]
            assert all(torch.equal(t,state["model"][k])for k,t in net.items())
            assert len(state["history"])==648 and all(int(v["step"])==648 for v in state["optimizer"]["state"].values())
    print("inputs",len(data),"training labels",count,"local models",len(local))


def validate(d,root,stage):
    priced=stage=="priced"
    arms=PRICED if priced else DECISION
    maps(d,root,stage,arms)
    assay(d,stage,root)
    models={q["kind"]+"_"+q["seed"]:q["weights"] for q in read(d/"value_training.csv")}
    models.update({"point_"+q["seed"]:q["weights"] for q in read(d/"value_point.csv")})
    for m in ("direct","prior"):
        t=read(d/(stage+"_"+m+".csv"))
        matches={(v["scene"],v["arm"]):v for v in t}
        costs=read(d/(stage+"_"+m+"_maps.csv"))
        frozen={(v["scene"],v["arm"]):v for v in read(d/("equal_"+m+"_maps.csv"))}
        for s in PANEL:
            if root:
                dest=root/stage/m/"maps"/s
                rows=[{k:str(v)for k,v in t.items()}for t in json.loads((dest/"sealed.json").read_text())]
                original={v["arm"]:{k:str(x)for k,x in v.items()}for v in json.loads((root/"equal"/m/"maps"/s/"sealed.json").read_text())}
            elif s not in COR:
                rows=[r for r in costs if r["scene"]==s]
                original={k:frozen[s,k] for k in ("decline","random","geometry")}
            else:
                continue
            for q in rows:
                a=q["arm"]
                if a in models:
                    assert q["model"]==models[a]
                else:
                    assert q["model"]==("none"if a in ("decline","random","geometry","held","zero","analytic")else models["joint_11"])
                if priced:
                    if a in ("decline","random","geometry"):
                        assert original[a]["field"]==q["field"]
                    for k in ("initial","size","points","old","new","options_old","options_new"):
                        assert q[k]==original["decline"][k]
                else:
                    assert int(q["points"])==sum(int(q[k])for k in ("start_n","added","detail"))
                    assert int(q["moved"])==0 if a!="feedback" else int(q["moved"])<=int(q["old"])
        for cohort in (PANEL[:16],COR):
            for k in (("geometry","smooth") if priced else ("analytic","held"))+("point",*MIX):
                names=[f"{k}_{j}" for j in TRIALS] if k in ("point",*MIX) else [k]
                base="decline"if priced else "compact"
                def change(metric):
                    return [sum(int(matches[s,a][metric])-int(matches[s,base][metric])for s in cohort)for a in names]
                print(m,len(cohort),k,*[round(mean(change(key)),2) for key in ("ok10","ok2","harmed","miss","close")],
                      change("ok10"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--part",choices=("offers","training","priced","decision"),required=True)
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    d=root/"results"if root else PUBLIC
    if a.part=="offers":
        offers(d,root)
    elif a.part=="training":
        train(d,root,"value")
        causes(d,root,"value")
        sched={q["seed"]:q["schedule"] for q in read(d/"material_training.csv")}
        assert all(q["schedule"]==sched[q["seed"]]for q in read(d/"value_training.csv"))
    else:
        validate(d,root,a.part)
