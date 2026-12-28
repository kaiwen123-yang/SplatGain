"""Recompute from published counters. --live also checks raw receipts and delivery."""
import argparse
import os
import json
import math
from pathlib import Path
from statistics import mean
from experiments.v5_audit import read,sha,TUM,ETH,SCAN,COR,PANEL,TRIALS,METRICS
from experiments.v5_summary import verify_group,clock_check

KINDS="aligned average pooled permuted internal outside".split()
CONTROL="uniform mismatch freeze retain thin noextra silent round nodrop".split()
ARMS=[f"{a}_{j}"for j in TRIALS for a in KINDS]+[a+"_11"for a in CONTROL]
PUBLIC=Path(__file__).resolve().parents[1]/"results/v6"


def recount(path,arms):
    tables=read(path)
    scores={(q["scene"],q["arm"]):q for q in tables}
    assert len(tables)==len(scores)==len(arms)*19
    for s in PANEL:
        group=[scores[s,a]for a in arms]
        for k in ("views","edge","lost","valid","channels","r3_n","r7_n","obj3_n","obj7_n"):
            assert len({q[k]for q in group})==1
        for t in group:
            def v(k):
                return float(t[k])
            assert v("ok10")+v("close")+v("miss")+v("distant")==v("valid")==v("hits")+v("miss")
            assert v("net")==v("gained")-v("harmed")==v("ok10")-int(group[0]["ok10"])
            for k in ("ok10","ok2","edge10","close","miss","distant"):
                assert abs(100*v(k)/v("edge"if k=="edge10"else "valid")-v(k+"_pct"))<1.e-8
            assert abs(v("mae_cm")-100*v("abs_m")/v("hits"))<1.e-8
            assert abs(v("psnr")-10*math.log10(65025*v("channels")/v("sse")))<1.e-8
            assert all(0<=v(k+"_hit")<=v(k+"_n") for k in ("r3","r7","obj3","obj7"))
            assert all(math.isfinite(v(k))for k in METRICS)
    def total(g,k):
        return sum(int(scores[s,"compact"][k])for s in g)
    assert [total(g,"views")for g in (TUM,ETH,SCAN,COR)]==[81,348,44,1158]
    assert total(COR,"lost")==6 and total(COR,"valid")==182225898
    assert total(SCAN,"obj3_n")==2330 and total(SCAN,"obj7_n")==11599
    print(path.name,len(scores),sum(int(q["views"]) for q in tables))
    return scores


def live(root,sub,arms,scores):
    for s in PANEL:
        d=root/sub/"maps"/s
        sealed=json.loads((d/"sealed.json").read_text())
        assert [q["arm"]for q in sealed]==arms
        for q in sealed:
            assert sha(d/(q["arm"]+".sgx"))==q["field"]
        f=root/sub/"results"/("panel_"+s+".csv")
        assert read(f)==[scores[s,a]for a in ["compact",*arms]]


def main(d,root):
    models=read(d/"training.csv")
    known={(q["kind"],q["seed"]):q for q in models}
    assert len(known)==len(models)==len({q["weights"]for q in models})==18
    for j in TRIALS:
        assert len({known[k,str(j)]["prior"]for k in KINDS})==1
    for q in models:
        assert int(q["parameters"])==42838120 and int(q["updates"])==216
        assert min(float(q[k]) for k in ("head_change","trunk_change"))>0
        if root:
            import torch
            folder=root/"model"/(q["kind"]+"_"+q["seed"])
            assert sha(folder/"net.pt")==q["weights"] and sha(folder/"curve.csv")==q["curve"]
            state=torch.load(folder/"state.pt",map_location="cpu",mmap=True,weights_only=True)
            saved=torch.load(folder/"net.pt",map_location="cpu",mmap=True,weights_only=True)
            assert len(state["history"])==216 and all(float(x["step"])==216 for x in state["optim"]["state"].values())
            assert all(torch.equal(t,state["weights"][k])for k,t in saved.items())
    m=read(d/"maps.csv")
    assert len(m)==len({(q["scene"],q["arm"])for q in m})==432
    for q in m:
        assert q["scene"] in PANEL[:16] and q["arm"] in ARMS
        a,j=q["arm"].split("_")
        assert q["model"]==known[a if a in KINDS else "aligned",j]["weights"]
        assert int(q["bytes"])==72+20*int(q["points"])
    scores=recount(d/"scores.csv",["compact",*ARMS])
    probe=[r["arm"] for r in read(d/"probe.csv")if r["scene"]==TUM[0]]
    assert len(probe)==11
    earlier=recount(d/"probe.csv",probe)
    if root:
        for g,n in (("main6",58),("probe",38),("evidence",5),("layers",5)):
            verify_group(root,g,n)
        live(root,"",ARMS,scores)
        live(root,"probe",probe[1:],earlier)
    layers=read(d/"layers.csv")
    assert all(float(r["max_error"])<1.e-4 and int(r["mismatch"])==0 for r in layers)
    for a in ("base","aligned","average","pooled","thin","noextra","retain","v5"):
        for rad in ("3","7"):
            for kind,n in (("center",2330 if rad=="3" else 11599),("flank",4458 if rad=="3"else 21285)):
                group=[r for r in layers if (r["arm"],r["radius"],r["role"])==(a,rad,kind)]
                assert sum(int(r["n"]) for r in group)==n
                if kind=="center":
                    key="compact" if a=="base" else "joint" if a=="v5"else a+"_11"
                    assert sum(int(r["three_shape"])for r in group)==sum(int((earlier if a=="v5" else scores)[s,key]["obj"+rad+"_hit"])for s in SCAN)
    for g in (TUM,ETH,SCAN,COR):
        for alt in KINDS[1:]:
            def quality(s,a,j):
                return float(scores[s,f"{a}_{j}"]["ok10_pct"])
            dif=[mean(quality(s,"aligned",j)-quality(s,alt,j)for j in TRIALS)for s in g]
            print(g[0],alt,round(mean(dif),6),sum(x>0 for x in dif),len(g),
                  round(min((sum(dif)-x)/(len(g)-1)for x in dif),6))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--clock",action="store_true")
    args=parser.parse_args()
    root=Path(os.environ["SG_RUN"]) if args.live else None
    d=root/"results"if root else PUBLIC
    if args.clock:
        clock_check(d,root,"v6")
    else:
        main(d,root)
