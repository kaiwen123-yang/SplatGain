"""Verify class denominators before interpreting controlled restoration probes."""
import argparse
import os
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,TRIALS,verify_group
from experiments.v7_owner_check import INNER,MODES,KINDS


def check(d,root,family,j):
    actors=dict(G=KINDS,H=("joint","pooled","outer","both","features","noexchange"),
                I=("joint","pooled","outer","both","detached","untaught"))[family]+("local",)
    name=f"effects_{family.lower()}_{j}"
    rows=read(d/(name+".csv"))
    counts={(t["scene"],t["variant"]):t for t in read(d/"interventions.csv")}
    old={(t["scene"],t["variant"]):t for t in read(d/"windows_train.csv")}
    fields=("policy","restoration")if family=="I"else ("policy",)
    data={(r["kind"],r["scene"],r["variant"],r["head"]):r for r in rows}
    assert len(data)==len(rows)==len(actors)*len(INNER)*3*len(fields)
    if root:
        verify_group(root,name,len(actors))
        assert rows==[t for k in actors for t in read(d/(name+"_"+k+".csv"))]
        from experiments.v7_effects import model
        module,_=model(family)
    for k in actors:
        codes={r["model"]for r in rows if r["kind"]==k}
        assert len(codes)==1
        if root:
            assert codes=={module.verify(k,j)[0]["weights"]}
        for head in fields:
            for s in INNER:
                for v in MODES:
                    q=data[k,s,v,head]
                    assert int(q["seed"])==j and q["family"]==family
                    ref=data["joint",s,v,"policy"]
                    for key in ("matches","moving","shift_origin","static_origin","before_mm","before_mrad"):
                        assert q[key]==ref[key]
                    for i in range(4):
                        n=sum(int(q[f"c{i}{l}"])for l in range(4))
                        assert n==int(counts[s,v][f"role{i}"])
                        assert sum(int(q[f"s{i}{l}"])for l in range(4))==int(old[s,v][f"class{i}"])
                        assert 0<=float(q[f"ap{i}"])<=1 if n else float(q[f"ap{i}"])==-1.
                    assert int(q["n"])+int(counts[s,v]["ambiguous"])==184320
            sub=[data[k,s,"mixed",head]for s in INNER]
            def average(key,source=sub):
                return round(mean(float(t[key])for t in source),5)
            def total(key):
                return sum(int(t[key])for t in sub)
            recall=[total(f"c{i}{i}")/sum(total(f"c{i}{t}")for t in range(4))for i in range(4)]
            print(family,j,k,head,round(mean(recall),5),*[average("ap"+str(i))for i in range(1,4)],
                  *[average(key)for key in ("brier","before_mm","after_mm","static_mm","shift_mm")],
                  average("after_mm",[data[k,s,"real",head]for s in INNER]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--family",required=True,choices=("G","H","I"))
    p.add_argument("--seed",type=int,required=True,choices=TRIALS)
    p.add_argument("--live",action="store_true")
    a=p.parse_args()
    root=Path(os.environ["SG_RUN"])if a.live else None
    check(root/"results" if root else PUBLIC,root,a.family,a.seed)
