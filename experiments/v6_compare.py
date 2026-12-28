"""Paired denominators, controls and delivery checks for surface and second training."""
import argparse
import os
from pathlib import Path
from statistics import mean
from experiments.v6_audit import PUBLIC,read,live,sha,verify_group,recount,PANEL,COR,SCAN,TRIALS,ETH,TUM,METRICS

SURF="analytic raw cut even rotate strong fade keep all safe locked select poolraw poolselect meanraw meanselect".split()
KINDS="route gated shuffled external frame flat".split()
ROUTE=[f"{k}_{j}"for j in TRIALS for k in KINDS]+"double unprotected uniform freeze retain silent anchored corrected".split()


def inspect_fields(d,root,name,sub,arms,meta=None):
    rows=read(d/(name+"_fields.csv"))
    assert len(rows)==len(arms)*16
    fields={(r["scene"],r["arm"]):r for r in rows}
    for s in PANEL[:16]:
        group=[fields[s,a]for a in arms]
        assert len({int(r["points"])-int(r["births"])for r in group})==1
        for q in group:
            assert int(q.get("size",q.get("bytes")))==72+int(q["points"])*20
            if root:
                assert sha(root/sub/"maps"/s/(q["arm"]+".sgx"))==q["field"]
        if meta is not None:
            for a in arms[:-2]:
                k,j=a.split("_") if "_" in a else ("route","11")
                assert fields[s,a]["model"]==meta[k,j]["weights"]
            assert fields[s,"anchored"]["model"]==fields[s,"corrected"]["model"]
        else:
            assert len({q["source"]for q in group})==1
            assert int(fields[s,"keep"]["old_edits"])==0
            assert len({fields[s,a]["points"]for a in ("cut","even","rotate")})==1
    return fields


def surface(d,root):
    if root:
        verify_group(root,"surface",76)
    for m in ("direct","prior"):
        sub="surface/"+m
        inspect_fields(d,root,m,sub,SURF)
        scores=recount(d/(m+"_surface.csv"),["compact",*SURF])
        if root:
            live(root,sub,SURF,scores)
        for a in ["compact",*SURF]:
            print(m,a,*[round(mean(float(scores[s,a]["ok10_pct"])for s in g),5)for g in (TUM,ETH,SCAN,COR)],
                  *[sum(int(scores[s,a][k])for s in SCAN)for k in ("obj3_hit","obj7_hit")],
                  *[sum(int(scores[s,a][k])for s in COR)for k in ("gained","harmed","net","miss","close")])


def route(d,root):
    if root:
        verify_group(root,"credits",6)
        verify_group(root,"route",58)
    fits=read(d/"route_training.csv")
    meta={(r["kind"],r["seed"]):r for r in fits}
    assert len(meta)==len(fits)==len({r["weights"]for r in fits})==18
    for j in TRIALS:
        assert len({meta[k,str(j)]["prior"]for k in KINDS})==1
    for r in fits:
        assert int(r["parameters"])==42846568 and int(r["updates"])==216
        assert min(float(r[k])for k in ("trunk_change","head_change"))>0
        if root:
            import torch
            p=root/"route/model"/(r["kind"]+"_"+r["seed"])
            assert sha(p/"net.pt")==r["weights"] and sha(p/"curve.csv")==r["curve"]
            a,b=(torch.load(p/(k+".pt"),map_location="cpu",weights_only=True,mmap=True)for k in ("net","state"))
            assert all(torch.equal(v,b["weights"][k])for k,v in a.items())
            assert all(float(v["step"])==216 for v in b["optim"]["state"].values())
    inspect_fields(d,root,"route","route",ROUTE,meta)
    scores=recount(d/"route_scores.csv",["compact",*ROUTE])
    if root:
        live(root,"route",ROUTE,scores)
    for g in (TUM,ETH,SCAN,COR):
        for a in ["compact",*KINDS,*ROUTE[18:]]:
            arms=[a] if a not in KINDS else [a+"_"+str(j)for j in TRIALS]
            items=[scores[s,k] for s in g for k in arms]
            print(g[0],a,*[round(mean(float(t[k])for t in items),6)for k in METRICS],
                  *[round(sum(int(t[k])for t in items)/len(arms),2)for k in ("obj3_hit","obj7_hit","net")])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--route",action="store_true")
    opt=parser.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    (route if opt.route else surface)(root/"results" if root else PUBLIC,root)
