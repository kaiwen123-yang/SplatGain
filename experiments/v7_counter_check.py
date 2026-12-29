"""Recompute the intervention and actual write comparisons. Do not infer geometry from the value loss."""
import argparse
import os
import json
import math
from statistics import mean
from pathlib import Path
from experiments.v7_counter_grid import ARMS,ACTORS,WRITES,SEEDS,stage
from experiments.v7_results import PUBLIC,read,sha,verify_group
from experiments.v7_inner_check import validate_scores
from experiments.v7_virtual_check import table
from experiments.v7_compare import SCENES
from experiments.v7_protocol import PLACE


def training(d,root,j):
    name=f"countervalue_{j}"
    previous=read(d/f"observed_fit_{j}_models.csv")
    pilot=read(d/"countervalue_pilot.csv")
    rows=read(d/f"{name}_models.csv")
    metrics=read(d/f"{name}_validation.csv")
    reference=read(d/f"observed_fit_{j}_validation.csv")
    if root:
        from experiments.v7_countervalue import verify
        verify_group(root,name,len(ACTORS))
    assert [t["kind"]for t in rows]==[t["kind"]for t in pilot]==list(ACTORS)
    assert len({r["start"]for r in rows})==1 and len({r["start"]for r in pilot})==1
    assert len(metrics)==len(rows)*12 and len({r["weights"]for r in rows})==len(rows)
    for r,p in zip(rows,pilot,strict=True):
        assert j!=11 or r["start"]==p["start"]
        assert p["parameters"]==r["parameters"]and r["steps"]=="3240"and int(r["seed"])==j
        assert r["schedule"]==previous[0]["schedule"]
        assert all(math.isfinite(float(p[k]))for k in ("loss","value","norm"))
        assert 0.<float(p["norm"])and int(r["peak"])>0
        k=r["kind"]
        data=[v for v in metrics if v["kind"]==k]
        if root:
            result,logs=verify(k,j)
            assert r=={a:str(b)for a,b in result.items()}
            assert data==[{a:str(b)for a,b in v.items()}for v in logs]
        for s in PLACE:
            for v in ("mixed","motion","real"):
                x,=[u for u in data if u["scene"]==s and u["variant"]==v]
                y,=[u for u in reference if u["scene"]==s and u["variant"]==v and u["kind"]=="joint"]
                assert all(x[a]==y[a]for a in ("before_t","before_r","center_n","side_n","rear_n"))
                for prefix,n in (("l",3),("c",4)):
                    for a in range(n):
                        assert sum(int(x[f"{prefix}{a}{i}"])-int(y[f"{prefix}{a}{i}"])for i in range(n))==0
                assert all(math.isfinite(float(x[key]))for key in ("loss","layer","cause","camera","value"))
        def sm(f,v="mixed"):
            return sum(int(t[f])for t in data if t["variant"]==v)
        def avg(f):
            return mean(float(t[f])for t in data if t["variant"]=="mixed")
        score=mean(sm(f"c{i}{i}")/sum(sm(f"c{i}{a}")for a in range(4))for i in range(4))
        print(j,k,round(score,6),round(10*avg("after_t"),5),round(5*avg("after_r"),5),
              *[sm(k,"real")for k in ("center_hit","side_hit","rear_hit","rear_pred")])
    return {q["kind"]:q["weights"]for q in rows}


def maps(d,root,j,ids):
    tag=stage(j)
    fixed=table(read(d/f"assay_{tag}.csv"))
    actions=table(read(d/f"{tag}_edits.csv"))
    assert len(fixed)==4*(len(ARMS)+4)and len(actions)==8*len(ARMS)
    if root:
        from splatgain.v7_countercommit import audit
        verify_group(root,tag,16)
        verify_group(root,"assay_"+tag,4)
        assert actions==table([r for s in (*SCENES,*PLACE)for r in read(d/f"{tag}_edits_{s}.csv")])
    for m,scenes in (("direct",SCENES),("inner",PLACE)):
        logs=read(d/f"{tag}_{m}.csv")
        values=table(logs)if m=="direct"else validate_scores(logs,scenes,ARMS)
        ref=table(read(d/f"interaction_field_{j}_{m}.csv"))
        fields=table(read(d/f"{tag}_{m}_maps.csv"))
        assert len(values)==4*(len(ARMS)+int(m=="direct"))and len(fields)==4*len(ARMS)
        for s in scenes:
            if root:
                folder=root/tag/m/"maps"/s
                saved=json.loads((folder/"sealed.json").read_text())
                assert [fields[s,a]for a in ARMS]==[{k:str(v)for k,v in r.items()}for r in saved]
                assert all(sha(folder/(t["arm"]+".sgx"))==t["field"]for t in saved)
                src=root/tag/f"direct/results/panel_{s}.csv"if m=="direct"else d/f"{tag}_inner_{s}.csv"
                assert read(src)==[q for q in logs if q["scene"]==s]
                if m=="direct":
                    assert [v for (n,k),v in fixed.items()if n==s]==[dict(mode=m,**r)for r in read(d/f"assay_{tag}_direct_{s}.csv")]
            for a in ARMS:
                field=fields[s,a]
                row=values[s,a]
                v=actions[s,a]
                assert v["points"]==field["points"]and v["sha"]==field["field"]
                assert int(v["seed"])==j and row["valid"]==ref[s,"candidate"]["valid"]
                assert int(row["gained"])-int(row["harmed"])==int(row["net"])
                if a in ARMS[:2]:
                    assert v["model"]=="none"and all(row[k]==ref[s,a][k]for k in ("sse","ok2","ok10","miss","close","obj3_hit","obj7_hit"))
                else:
                    assert v["model"]==ids[a.split("_")[0]]
                    assert all(0.<=float(v["w_"+k])<=1. for k in ("camera","old","birth"))
            assert int(actions[s,"joint_test_nobirth"]["born"])==0
            assert int(actions[s,"joint_test_noold"]["lower"])==int(actions[s,"joint_test_noold"]["raised"])==0
            for key in ACTORS:
                group={k:actions[s,key+"_"+k]for k in WRITES}
                assert int(group["empty"]["volume"])==0
                assert all(group["swapped"][k]==group["flex"][k]for k in ("born","raised","lower","volume"))
                assert len({group[k]["points"]for k in ("direct","empty","flex","swapped")})==1
                if root:
                    audit({k:(folder/(key+"_"+k+".sgx")).read_bytes()for k in ("empty","direct","flex","swapped")},
                       int(fields[s,"candidate"]["points"]))
        for a in ARMS:
            def average(k):
                return round(mean(float(values[s,a][k])for s in scenes),6)
            paired=a.rsplit("_",1)[-1] in ("direct","empty","flex","swapped")
            base=a.split("_")[0]+"_empty"if paired else "candidate"
            def delta(k):
                return sum(int(values[s,a][k])-int(values[s,base][k])for s in scenes)
            hit=[sum(int(values[s,a][f"obj{r}_hit"])for s in scenes)for r in (3,7)]
            if m=="direct":
                for r,n in ((3,1214),(7,5870)):
                    assert sum(int(fixed[s,a][f"r{r}_n"])for s in scenes)==n
                    hit.append(sum(int(fixed[s,a][f"r{r}_shape"])for s in scenes))
            print(m,a,*hit,delta("ok10"),delta("miss"),delta("close"),
                  *[average(k)for k in ("ok10_pct","ok2_pct","miss_pct","lpips")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--live",action="store_true")
    p.add_argument("--maps",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results"if root else PUBLIC
    ids=training(d,root,opt.seed)
    if opt.maps:
        maps(d,root,opt.seed,ids)
