"""Recount matched interventions and map metrics with no draw-time dependencies."""
import argparse
import os
import json
from pathlib import Path
from statistics import mean
from experiments.v5_audit import read,sha,TUM,ETH,SCAN,COR,TRIALS,METRICS,PANEL
from experiments.v5_summary import verify_group
from experiments.v6_audit import recount
from experiments.v7_audit import PUBLIC,OLD

KINDS="joint pooled outer both shuffled unlabelled".split()
ARMS=[f"{k}_{j}"for j in TRIALS for k in KINDS]+"fixed retain nobirth mute neutral permute".split()
VARIANTS=("mix4","camera","surface","missing")


def verify_training(d,root=None,anchor=False):
    receipts=read(d/("anchor_training.csv" if anchor else "training.csv"))
    meta={(r["kind"],r["seed"]):r for r in receipts}
    assert len(receipts)==len(meta)==len({r["weights"]for r in receipts})==18
    for j in TRIALS:
        group=[meta[k,str(j)]for k in KINDS]
        assert all(len({t[k]for t in group})==1 for k in ("start","schedule","prior"))
    for q in receipts:
        assert int(q["parameters"])==(42906864 if anchor else 42838498) and int(q["steps"])==432
        assert min(float(q[k])for k in ("trunk","head"))>0
    if root:
        verify_group(root,"observe",6)
        if anchor:
            verify_group(root,"anchor",26)
        else:
            verify_group(root,"fit7",20)
        for q in receipts:
            import torch
            p=root/("anchor/trained" if anchor else "cause")/(q["kind"]+"_"+q["seed"])
            assert sha(p/"net.pt")==q["weights"] and sha(p/"curve.csv")==q["history"]
            end,state=(torch.load(p/(s+".pt"),weights_only=True,map_location="cpu",mmap=True) for s in ("net","state"))
            assert all(torch.equal(t,state["model"][k])for k,t in end.items())
            assert all(int(v["step"])==432 for v in state["optimizer"]["state"].values())
            assert len(state["history"])==432
    print("Verified all trained weights",len(receipts))
    return meta


def summarize(items):
    counts=[[sum(int(q[f"n{i}{j}"])for q in items)for j in range(4)]for i in range(4)]
    total=sum(map(sum,counts))
    recall=[row[i]/sum(row) for i,row in enumerate(counts)if sum(row)]
    avg=lambda key:mean(float(q[key])for q in items)
    balanced=mean(recall)
    legal=sum(int(q["legal"])for q in items)
    def ratio(a,b):
        return sum(float(q[a])for q in items)/sum(float(q[b])for q in items)
    return [balanced,*recall,ratio("nll","n"),ratio("brier","n"),ratio("earned_m","potential_m"),
            avg("before_mm"),avg("after_mm"),avg("before_deg"),avg("after_deg"),
            1000*sum(float(q["before_m"])-float(q["after_m"])for q in items)/legal]


def causes(d,root=None,anchor=False):
    packets=read(d/"observations.csv")
    info={(r["scene"],r["variant"]):r for r in packets if r["variant"] in VARIANTS}
    assert len(packets)==384 and len(info)==64
    data=read(d/("anchor_causes.csv" if anchor else "causes.csv"))
    arms=ARMS+("blank wrongpose flatpose loose".split() if anchor else [])
    assert len(data)==len({(q["scene"],q["variant"],q["arm"])for q in data})==16*4*len(arms)
    if root:
        if not anchor:
            verify_group(root,"intervene",6)
        src=root/"anchor/results"if anchor else d
        assert data==[r for j in range(6)for r in read(src/f"cause_{j}.csv")]
    for q in data:
        assert q["arm"]in arms and q["scene"]in PANEL[:16] and q["variant"]in VARIANTS
        a=info[q["scene"],q["variant"]]
        assert q["legal"]==a["legal"]
        labels=("unchanged","camera","surface","missing")
        for i,k in enumerate(labels):
            n=sum(int(q[f"n{i}{j}"])for j in range(4))
            assert n==int(a[k])
            if i>0 and q["variant"] not in ("mix4",k):
                assert not n
        assert sum(int(a[k])for k in labels)==int(q["n"])
    print("BA, recalls, NLL, Brier, earned fraction, before and after mm, degrees, mean cost saved in mm")
    for v in VARIANTS:
        for arm in KINDS+["fixed","mute","neutral"]:
            rows=[q for q in data if q["arm"].split("_")[0]==arm and q["variant"]==v]
            print(v,arm,*[round(k,5)for k in summarize(rows)])


def maps(d,root,stage,arms,*,modes=("direct","prior"),extras=0):
    if root:
        verify_group(root,stage,len(PANEL)*2*len(modes)+extras)
    for m in modes:
        path=d/(stage+"_"+m)
        data=recount(path.with_suffix(".csv"),["compact",*arms])
        previous={(r["scene"],r["arm"]):r for r in read(OLD/(m+"_pair.csv"))}
        meta=read(d/(path.name+"_maps.csv"))
        idx={(r["scene"],r["arm"]):r for r in meta}
        assert len(idx)==len(meta)==16*len(arms)
        for s in PANEL:
            assert all(data[s,"compact"][k]==previous[s,"compact"][k]for k in ("valid","ok10","sse","views","miss","lost"))
            if root:
                folder=root/stage/m/"maps"/s
                raw=json.loads((folder/"sealed.json").read_text())
                assert [q["arm"]for q in raw]==list(arms)
                assert len({q["initial"]for q in raw})==1
                for q in raw:
                    assert sha(folder/(q["arm"]+".sgx"))==q["field"]
                    if s not in COR:
                        assert all(str(q[k])==v for k,v in idx[s,q["arm"]].items())
                assert read(root/stage/m/"results"/("panel_"+s+".csv"))==[data[s,a]for a in ["compact",*arms]]
            if s not in COR:
                for a in arms:
                    r=idx[s,a]
                    assert int(r["size"])==72+20*int(r["points"])
        for a in arms:
            if a.endswith(("_29","_47")):
                continue
            variants=[a[:-2]+str(j)for j in TRIALS] if a.endswith("_11") and a[:-2]+"47"in arms else [a]
            sample=lambda g:[data[s,k]for k in variants for s in g]
            avg=lambda g,k:mean(float(r[k])for r in sample(g))
            count=lambda g,k:sum(int(r[k])for r in sample(g))/len(variants)
            print(m,a,*[round(avg(g,"ok10_pct"),5)for g in (TUM,ETH,SCAN,COR)],
                  *[round(count(SCAN,k),2)for k in ("obj3_hit","obj7_hit")],
                  *[round(count(COR,k),2)for k in ("gained","harmed","net","miss","close")])


def subset(d,root,stage,scenes,modes,n):
    if root:
        verify_group(root,stage,2*len(modes)*len(scenes))
    for m in modes:
        rows=read(d/(stage+"_"+m+".csv"))
        fields=read(d/(stage+"_"+m+"_maps.csv"))
        assert len(rows)==len(scenes)*(n+1)
        assert len(fields)==len(set(scenes)-set(COR))*n
        ref={(r["scene"],r["arm"]):r for r in read(OLD/(m+"_pair.csv"))}
        arms=None
        for s in scenes:
            panel=[q for q in rows if q["scene"]==s]
            names=[q["arm"] for q in panel]
            if arms is None:
                arms=names
            assert names==arms and len(set(names))==n+1 and names[0]=="compact"
            assert all(panel[0][k]==ref[s,"compact"][k]for k in ("sse","valid","views","ok10","miss"))
            for t in panel:
                assert int(t["gained"])-int(t["harmed"])==int(t["net"])==int(t["ok10"])-int(panel[0]["ok10"])
                assert sum(int(t[k])for k in ("ok10","miss","close","distant"))==int(t["valid"])
                assert all(t[k]==panel[0][k]for k in ("valid","lost","views","obj3_n","obj7_n"))
            if root:
                folder=root/stage/m/"maps"/s
                records=json.loads((folder/"sealed.json").read_text())
                assert [q["arm"] for q in records]==arms[1:]
                assert all(sha(folder/(q["arm"]+".sgx"))==q["field"] for q in records)
                assert panel==read(root/stage/m/"results"/("panel_"+s+".csv"))
                if s not in COR:
                    assert [{k:str(v)for k,v in q.items()}for q in records]==[q for q in fields if q["scene"]==s]
        print(stage,m,len(rows),sum(int(r["views"])for r in rows))


def support(d,root):
    if root:
        for g,n in (("flow",6),("pose",16),("register",6)):
            verify_group(root,g,n)
    signals=read(d/"registration.csv")
    pos=read(d/"pose.csv")
    assert len(signals)==320 and len(pos)==192 and len(read(d/"pairs.csv"))==104
    for v in VARIANTS:
        for a in ("zero","graph","photo","attenuate","mixed"):
            rows=[q for q in signals if (q["variant"],q["arm"])==(v,a)]
            assert len(rows)==16 and set(q["scene"] for q in rows)==set(PANEL[:16])
            if a=="graph":
                for q in rows:
                    old,=[t for t in pos if (t["scene"],t["variant"],t["arm"])==
                          (q["scene"],v if v in ("camera","mix4")else "clean","trust")]
                    assert all(abs(float(q[k])-float(old[k]))<1.e-6 for k in ("mm","deg"))
            print(v,a,*[round(mean(float(q[k]) for q in rows),6)for k in ("mm","deg")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--part",choices=["train","causes","maps","risk","geometry","reserve","edge"],default="train")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"]) if opt.live else None
    d=root/"results"if root else PUBLIC
    if opt.part=="train":
        verify_training(d,root)
    elif opt.part=="causes":
        causes(d,root)
    elif opt.part=="geometry":
        support(d,root)
    elif opt.part=="edge":
        subset(d,root,"edge",("vista","vista_new","vista_b3","office","1_desk","cables_1","lap3"),("direct",),14)
    elif opt.part=="reserve":
        subset(d,root,"reserve",("vista","vista_new","vista_b3","office","1_desk","cables_1",*COR),("direct","prior"),14)
    elif opt.part=="risk":
        maps(d,root,"risk","raw vote value care holes cap balance old protect color fixcap fixold".split())
    else:
        maps(d,root,"causemap",ARMS+["protect"])
