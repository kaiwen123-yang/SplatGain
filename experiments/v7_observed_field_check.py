"""Validate the real-camera L outputs with the same fixed masks and coverage controls as K."""
import os
import json
import argparse
from pathlib import Path
from statistics import mean
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_compare import SCENES
from experiments.v7_inner_check import validate_scores
from experiments.v7_virtual_check import table
from experiments.v7_protocol import PLACE,SEEDS
from experiments.v7_observed_grid import ARMS,ACTORS,stage


def check(d,root,j):
    tag=stage(j)
    if root:
        verify_group(root,tag,16)
        verify_group(root,"assay_"+tag,4)
    models={q["kind"]:q["weights"]for q in read(d/f"observed_fit_{j}_models.csv")}
    assert tuple(models)==ACTORS
    updates=table(read(d/(tag+"_edits.csv")))
    assert len(updates)==8*len(ARMS)
    assay=table(read(d/("assay_"+tag+".csv")))
    assert len(assay)==4*(len(ARMS)+4)
    for mode,group in (("direct",SCENES),("inner",PLACE)):
        maps=table(read(d/f"{tag}_{mode}_maps.csv"))
        scores=read(d/f"{tag}_{mode}.csv")
        index=validate_scores(scores,group,ARMS)if mode=="inner"else table(scores)
        assert len(maps)==4*len(ARMS)and len(index)==4*(len(ARMS)+int(mode=="direct"))
        refs=table(read(d/f"aperture_field_11_{mode}_maps.csv"))
        prior=table(read(d/f"aperture_field_11_{mode}.csv"))
        for s in group:
            if root:
                p=root/tag/mode/"maps"/s
                records=json.loads((p/"sealed.json").read_text())
                assert [maps[s,a]for a in ARMS]==[{k:str(v)for k,v in r.items()}for r in records]
                f=d/f"{tag}_inner_{s}.csv"if mode=="inner"else root/tag/f"direct/results/panel_{s}.csv"
                assert [r for r in scores if r["scene"]==s]==read(f)
                assert [r for r in updates.values()if r["scene"]==s]==read(d/f"{tag}_edits_{s}.csv")
                if mode=="direct":
                    expected=[dict(mode="direct",**r)for r in read(d/f"assay_{tag}_direct_{s}.csv")]
                    assert [r for (n,a),r in assay.items()if n==s]==expected
            for a in ARMS:
                row=index[s,a];q=maps[s,a];e=updates[s,a]
                kind=next((k for k in ACTORS if a.startswith(k+"_")),"joint")
                assert int(e["seed"])==j and e["model"]==("none"if a in ("protected","candidate","geometry")else models[kind])
                assert int(e["usable"])<=int(e["rays"])and q["points"]==e["points"]
                assert int(q["size"])==72+20*int(q["points"])
                if root:
                    assert sha(p/(a+".sgx"))==q["field"]
                if a in ("protected","candidate"):
                    assert q["field"]==refs[s,a]["field"]
                    assert all(row[k]==prior[s,a][k]for k in ("sse","ok2","ok10","miss","obj3_hit","obj7_hit"))
                before=index[s,"compact"if mode=="direct"else "protected"]
                assert int(row["ok10"])-int(before["ok10"])==int(row["net"])==int(row["gained"])-int(row["harmed"])
                assert all(row[k]==before[k]for k in ("valid","channels","views","obj3_n","obj7_n"))
                if a.endswith("_guard"):
                    prev=updates[s,kind+"_calibrated"]
                    assert prev["usable"]==e["usable"]and int(e["less"])<=int(prev["less"])
        for a in ARMS:
            def total(k,x=a):
                return sum(int(index[s,x][k])for s in group)
            def avg(k):
                return round(mean(float(index[s,a][k])for s in group),5)
            narrow=[]
            if mode=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(assay[s,a][f"r{r}_n"])for s in group)==n
                narrow=[sum(int(assay[s,a][name])for s in group)for name in ("r3_shape","r7_shape","r3_center")]
            print(mode,a,total("obj3_hit"),total("obj7_hit"),*narrow,
                   *[total(k)-total(k,"candidate")for k in ("miss","close")],
                   avg("ok10_pct"),avg("ok2_pct"),avg("lpips"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("seed",type=int,choices=SEEDS)
    args=p.parse_args()
    root=Path(os.environ["SG_RUN"])if args.live else None
    check(root/"results"if root else PUBLIC,root,args.seed)
