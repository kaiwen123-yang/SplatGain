"""Check paired interventions at identical frames, geometry and admission counts."""
import os
import argparse
import math
from pathlib import Path
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_protocol import PLACE,ACTORS,SEEDS

VARIANTS=("before","true_original","pose","old","motion","analytic","policy","assigned","permuted","hybrid",
          "full_policy","full_hybrid","full_legacy")
MODES=("real","motion","mixed")


def check(d,root,family,j):
    actors=ACTORS[family]if j==11 else ("joint","pooled","outer","local")
    tag=f"apply_{family.lower()}_{j}"
    entries=read(d/(tag+".csv"))
    source={(t["scene"],t["variant"]):t for t in read(d/"interventions.csv")}
    index={(t["scene"],t["variant"],t["kind"],t["arm"]):t for t in entries}
    assert len(index)==len(entries)==len(actors)*len(PLACE)*len(MODES)*len(VARIANTS)
    if root:
        from experiments.v7_effects import model
        module,_=model(family)
        verify_group(root,tag,12)
        assert entries==[q for s in PLACE for v in MODES for q in read(d/f"{tag}_{s}_{v}.csv")]
        hashes={k:module.verify(k,j)[0]["weights"]for k in actors}
    else:
        effects=read(d/f"effects_{family.lower()}_{j}.csv")
        hashes={q["kind"]:q["model"]for q in effects}
    for s in PLACE:
        for v in MODES:
            ref=source[s,v]
            start=index[s,v,"joint","before"]
            new=index[s,v,"joint","analytic"]["inserted"]
            for k in actors:
                for a in VARIANTS:
                    q=index[s,v,k,a]
                    assert q["family"]==family and int(q["seed"])==j and q["model"]==hashes[k]
                    assert q["count"]==ref["retained"]and q["eligible"]==start["eligible"]
                    assert q["inserted"]==("0"if a in VARIANTS[:5]else new)
                    for i,name in enumerate(("stable","camera","old_cost","missing","ambiguous")):
                        assert q["n_"+name]==ref["ambiguous"if i==4 else "role"+str(i)]
                    def val(field):
                        return float(q[field])
                    assert math.isclose(sum(val(h)for h in ("stable","camera","old_cost","missing","ambiguous")),
                                        val("reconstruction"),rel_tol=1.e-5,abs_tol=.025)
                    assert math.isclose(val("reconstruction")+val("novel")-val("degraded"),
                                        float(start["reconstruction"]),rel_tol=1.e-5,abs_tol=.1)
                    if a=="true_original":
                        assert val("reconstruction")==0.
                    for name in ("all_","object_","thin_"):
                        assert 0<=val(name+"ok2")<=val(name+"ok10")<=val(name+"count")
                        assert val(name+"ok10")-int(start[name+"ok10"])==val(name+"gain")-val(name+"harm")
                        assert val(name+"ok10")+val(name+"near")+val(name+"lost")<=val(name+"count")
                    if a in ("analytic","before","true_original"):
                        first=index[s,v,"joint",a]
                        assert all(q[key]==first[key]for key in ("all_ok10","all_lost","object_ok2","reconstruction"))
    for v in MODES:
        for k in actors:
            for a in VARIANTS:
                def total(action,key):
                    return sum(float(index[s,v,k,action][key])for s in PLACE)
                def change(h):
                    return total(a,h)-total("before",h)
                print(v,k,a,*[round(change(key),2)for key in
                     ("reconstruction","camera","old_cost","missing","all_ok10","all_lost","object_ok2","thin_ok10")])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("family",choices=tuple(ACTORS))
    cli.add_argument("seed",choices=SEEDS,type=int)
    cli.add_argument("--live",action="store_true")
    opts=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opts.live else None
    check(root/"results"if root else PUBLIC,root,opts.family,opts.seed)
