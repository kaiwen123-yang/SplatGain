"""Audit original-vs-updated transfer and provenance on both starts."""
import argparse
from pathlib import Path
import json
import os
from experiments.v7_transfer_names import stage,models,experiments
from experiments.v7_partition_check import PROBES
from experiments.v7_results import PUBLIC,PANEL,COR,maps,read,subset
from experiments.v7_compare import assay,SCENES


def check(d,root,family,j):
    name=stage(family,j)
    methods=experiments(family,j)
    subjects=PANEL if j==11 else PROBES
    if j==11:
        maps(d,root,name,methods)
    else:
        subset(d,root,name,PROBES,("direct","prior"),len(methods))
    assay(d,name,root)
    hashes={}
    if root:
        from experiments.v7_effects import model
        mod,_=model(family)
        hashes={a:mod.verify(a,j)[0]["weights"]for a in models(family,j)}
    else:
        for suffix in ("fit","local"):
            path=d/(("comp_"if family=="H"else "rest_")+suffix+"_models.csv")
            if path.is_file():
                hashes.update({a["kind"]:a["weights"]for a in read(path)if a["seed"]==str(j)})
    for m in ("direct","prior"):
        src={(t["scene"],t["arm"]):t for t in read(d/f"route_eval_{m}.csv")}
        scores={(t["scene"],t["arm"]):t for t in read(d/f"{name}_{m}.csv")}
        metadata=read(d/f"{name}_{m}_maps.csv")
        for s in subjects:
            for a,b in (("candidate","enriched"),("protected","protected"),("analytic","analytic")):
                assert all(scores[s,a][k]==src[s,b][k]for k in ("ok10","ok2","sse","miss","obj3_hit","obj7_hit","harmed"))
            fields=[r for r in metadata if r["scene"]==s]
            if root:
                fields=json.loads((root/name/m/"maps"/s/"sealed.json").read_text())
            if not fields:
                continue
            assert tuple(t["arm"]for t in fields)==methods
            for t in fields:
                a=t["arm"]
                assert t["input"]==fields[0]["field"]
                assert 0<=int(t["shrink"])<=int(t["eligible"])<=int(t["opened"])
                if a in methods[:4]:
                    assert t["model"]=="none"
                else:
                    k=a.split("_")[0]if "_"in a else "joint"
                    if k in hashes:
                        assert t["model"]==hashes[k]
                    assert int(t["points"])>=int(fields[1]["points"])
        for a in methods:
            def delta(k):
                return sum(int(scores[s,a][k])-int(scores[s,"compact"][k])for s in COR)
            print(m,a,*[delta(k)for k in ("ok10","harmed","miss","close")],
                  *[sum(int(scores[s,a][k])for s in SCENES) for k in ("obj3_hit","obj7_hit")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("family",choices=("H","I"))
    p.add_argument("seed",choices=(11,29,47),type=int)
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root,opt.family,opt.seed)
