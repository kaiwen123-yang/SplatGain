"""Reconcile every receipt, model, checksum, missing observation and denominator."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

TUM=("1_desk","1_desk2","1_xyz","1_room")
ETH=("cables_1","cables_2","plant_1","plant_scene_1","sfm_garden","sfm_lab_room_2")
SCAN=("bonn","vista","vista_new","vista_b3","meeting","office")
COR=("lap1","lap2","lap3")
PANEL=TUM+ETH+SCAN+COR
TRIALS=(11,29,47)
KINDS=("joint","plain","pool")
METRICS="ok10_pct ok2_pct edge10_pct miss_pct close_pct mae_cm psnr ssim lpips".split()
ARMS=("compact","seed","rule",*(f"{k}_{i}"for i in TRIALS for k in (*KINDS,"mute")),
      "fixed_11","rotate_11","round_11","front_11","retain_11")
PUBLIC=Path(__file__).resolve().parents[1]/"results/v5"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def table(d,key,data):
    p=d/(key+".csv")
    with p.with_suffix(".part").open("w",newline="")as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    p.with_suffix(".part").replace(p)


def collect(root,second=False):
    book=root/"receipts"
    home=root/"competitive" if second else root
    dest=home/"results"
    for group,n in ([("witness",5),("second",49)] if second else
                    [("sources",91),("packets",5),("trained",10),("fields",19),("panels",19)]):
        record=json.loads((book/(group+".json")).read_text())
        assert not record["failed"] and len(record["done"])==n,(group,len(record["done"]))
        for name,digest in record["done"].items():
            path=book/(group+"_"+name+".json")
            assert sha(path)==digest
            r=json.loads(path.read_text())
            assert r["exit"]==0 and sha(root/"log"/r["log"])==r["log_sha"]
            assert all(sha(root/f)==m for f,m in r["outputs"].items()),name
    trained=read(dest/"training.csv")
    import torch
    for q in trained:
        d=home/"trained"/(q["kind"]+"_"+q["seed"])
        assert q["curve"]==sha(d/"curve.csv") and q["weights"]==sha(d/"net.pt")
        state=torch.load(d/"state.pt",map_location="cpu",mmap=True,weights_only=True)
        saved=torch.load(d/"net.pt",map_location="cpu",mmap=True,weights_only=True)
        assert len(state["history"])==216 and all(float(x["step"])==216 for x in state["optim"]["state"].values())
        assert all(torch.equal(t,state["weights"][k])for k,t in saved.items())
    maps=[]
    stats=[]
    for s in PANEL:
        folder=home/("maps" if second else "delivery")/s
        items=json.loads((folder/"sealed.json").read_text())
        assert tuple(q["arm"] for q in items)==ARMS[1:]
        for q in items:
            f=folder/(q["arm"]+".sgx")
            assert q["field"]==sha(f) and q["bytes"]==f.stat().st_size==72+20*q["points"]
            assert q["bank"]==sha(root/"packets"/s/"seal.json")
            if s not in COR:
                maps.append(q)
        rows=read(dest/("panel_"+s+".csv"))
        assert tuple(q["arm"]for q in rows)==ARMS
        stats+=rows
    table(dest,"maps",maps)
    table(dest,"scores",stats)
    print("verified all maps and aggregate tables",len(stats),sum(int(t["views"])for t in stats))


def audit(d,second=False):
    trained=read(d/"training.csv")
    assert len(trained)==len({q["weights"]for q in trained})==9
    known={(r["kind"],r["seed"]):r for r in trained}
    for seed in TRIALS:
        group=[known[k,str(seed)]for k in KINDS]
        assert len({r["prior"]for r in group})==1
        assert all(int(r["updates"])==216 and float(r["trunk_change"])>0 and float(r["head_change"])>0
                   and int(r["parameters"])==(42687064 if second else 42673240) for r in group)
    m=read(d/"maps.csv")
    assert len(m)==len({(q["scene"],q["arm"])for q in m})==16*19
    for q in m:
        assert q["scene"] in PANEL[:16] and q["arm"] in ARMS[1:]
        if q["arm"]not in ("seed","rule"):
            a,j=q["arm"].split("_")
            assert q["model"]==known[(a if a in KINDS else "joint"),j]["weights"]
        assert int(q["bytes"])==72+20*int(q["points"])
    r=read(d/"scores.csv")
    scores={(q["scene"],q["arm"]):q for q in r}
    assert len(r)==len(scores)==19*20
    for s in PANEL:
        group=[scores[s,a]for a in ARMS]
        assert all(len({q[k]for q in group})==1 for k in ("views","edge","lost","valid","r3_n","r7_n","obj3_n","obj7_n"))
        if s not in COR:
            assert len({q["bank"]for q in m if q["scene"]==s})==1
        for t in group:
            def val(k):
                return float(t[k])
            assert val("ok10")+val("close")+val("miss")+val("distant")==val("valid")
            assert val("hits")+val("miss")==val("valid")
            assert val("net")==val("gained")-val("harmed")==val("ok10")-int(group[0]["ok10"])
            for k in ("ok10","ok2","edge10","close","miss","distant"):
                n=val("edge" if k=="edge10" else "valid")
                assert abs(100*val(k)/n-val(k+"_pct"))<1.e-8
            assert abs(val("mae_cm")-100*val("abs_m")/val("hits"))<1.e-8
            assert abs(val("psnr")-10*math.log10(65025*val("channels")/val("sse")))<1.e-8
            assert all(0<=val(k+"_hit")<=val(k+"_n") for k in ("r3","r7","obj3","obj7"))
            assert all(math.isfinite(val(k))for k in METRICS)
    def total(group,k):
        return sum(int(scores[s,"compact"][k])for s in group)
    assert [total(g,"views")for g in (TUM,ETH,SCAN,COR)]==[81,348,44,1158]
    assert total(COR,"lost")==6 and total(COR,"valid")==182225898
    assert total(SCAN,"obj3_n")==2330 and total(SCAN,"obj7_n")==11599
    print("training",len(trained),"maps",len(m)+57,"readouts",sum(int(q["views"])for q in r))
    for group in (TUM,ETH,SCAN,COR):
        print("cohort",group[0])
        for a in ("compact","joint","plain","pool","mute","fixed_11","front_11","retain_11"):
            arms=[a] if a in ARMS else [a+"_"+str(j)for j in TRIALS]
            sample=[scores[s,x]for s in group for x in arms]
            print(a,*[round(mean(float(q[k])for q in sample),5) for k in METRICS],
                  *[round(sum(int(t[k])for t in sample)/len(arms),2)for k in ("r3_hit","r7_hit","obj3_hit","obj7_hit","net")])
        for alt in ("plain","pool","mute"):
            diff=[[float(scores[s,f"joint_{j}"]["ok10_pct"])-float(scores[s,f"{alt}_{j}"]["ok10_pct"])
                  for j in TRIALS] for s in group]
            by_scene=list(map(mean,diff))
            print("joint minus",alt,round(mean(by_scene),6),"winning scenes",sum(k>0 for k in by_scene),
                  "seeds",*[round(mean(q),5)for q in zip(*diff)],"worst omission",
                  round(min(mean(by_scene[:i]+by_scene[i+1:])for i in range(len(group))),5))
    return scores


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    p=argparse.ArgumentParser()
    p.add_argument("--second",action="store_true")
    p.add_argument("--collect",action="store_true")
    arg=p.parse_args()
    if arg.collect:
        root=Path(os.environ["SG_RUN"])
        collect(root,arg.second)
        folder=(root/"competitive" if arg.second else root)/"results"
    else:
        folder=PUBLIC/"second" if arg.second else PUBLIC
    audit(folder,arg.second)
