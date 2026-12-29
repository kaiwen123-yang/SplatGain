"""Capacity, state, row, layer and calibrated maps for the inter-ray interactions."""
import argparse
from pathlib import Path
import os
import json
from statistics import mean
from experiments.v7_results import PUBLIC,read,verify_group,sha
from experiments.v7_compare import SCENES
from experiments.v7_virtual_check import table
from experiments.v7_inner_check import validate_scores
from experiments.v7_interaction_grid import ACTORS,ARMS,SIMPLE,SEEDS,stage
from experiments.v7_protocol import PLACE


def learned(d,root,j):
    tag=f"interdependent_{j}"
    records=read(d/(tag+"_models.csv"))
    base=read(d/f"observed_fit_{j}_models.csv")
    rows=read(d/(tag+"_validation.csv"))
    old=read(d/f"observed_fit_{j}_validation.csv")
    assert [r["kind"]for r in records]==list(ACTORS)
    assert len({r["weights"]for r in (*records,*base)})==len(ACTORS)+len(SIMPLE)
    assert len(rows)==len(ACTORS)*12 and len(old)==len(SIMPLE)*12
    if root:
        from experiments.v7_interdependence import verify
        verify_group(root,tag,len(ACTORS))
    for r in records:
        assert all(r[k]==base[0][k]for k in ("steps","parameters","start","schedule","seed"))
        assert r["steps"]=="3240"and r["parameters"]=="43241015"and int(r["seed"])==j
        k=r["kind"]
        group=[t for t in rows if t["kind"]==k]
        assert len(group)==12
        if root:
            meta,report=verify(k,j)
            assert r=={u:str(v)for u,v in meta.items()}
            assert group==[{u:str(v)for u,v in t.items()}for t in report]
        for s in PLACE:
            for v in ("real","motion","mixed"):
                x,=[t for t in group if t["variant"]==v and t["scene"]==s]
                y,=[t for t in old if t["variant"]==v and t["scene"]==s and t["kind"]=="joint"]
                assert all(x[a]==y[a]for a in ("center_n","side_n","rear_n","before_t","before_r"))
                for prefix,n in (("l",3),("c",4)):
                    for h in range(n):
                        assert sum(int(x[f"{prefix}{h}{i}"])-int(y[f"{prefix}{h}{i}"])for i in range(n))==0
    for family,source,actors in (("L",old,SIMPLE),("M",rows,ACTORS)):
        for k in actors:
            def sm(name,mode="real"):
                return sum(int(q[name])for q in source if q["kind"]==k and q["variant"]==mode)
            def acc(i):
                return sm(f"c{i}{i}","mixed")/sum(sm(f"c{i}{a}","mixed")for a in range(4))
            def average(name):
                return mean(float(q[name])for q in source if q["kind"]==k and q["variant"]=="mixed")
            print(family,k,round(mean(acc(i)for i in range(4)),5),round(10*average("after_t"),4),round(5*average("after_r"),4),
                  *[sm(t)for t in ("center_hit","side_hit","rear_hit","rear_pred")])


def maps(d,root,j):
    tag=stage(j)
    weights={q["kind"]:q["weights"]for q in read(d/f"interdependent_{j}_models.csv")}
    info=table(read(d/f"{tag}_edits.csv"))
    fixed=table(read(d/f"assay_{tag}.csv"))
    before=table(read(d/f"assay_observed_field_{j}.csv"))
    assert len(fixed)==4*(len(ARMS)+4)and len(info)==8*len(ARMS)
    if root:
        verify_group(root,tag,16)
        verify_group(root,"assay_"+tag,4)
    for mode,names in (("direct",SCENES),("inner",PLACE)):
        fields=table(read(d/f"{tag}_{mode}_maps.csv"))
        values=read(d/f"{tag}_{mode}.csv")
        prior=table(read(d/f"observed_field_{j}_{mode}.csv"))
        stats=validate_scores(values,names,ARMS)if mode=="inner"else table(values)
        assert len(fields)==4*len(ARMS)and len(stats)==4*(len(ARMS)+int(mode=="direct"))
        for s in names:
            if root:
                folder=root/tag/mode/"maps"/s
                records=json.loads((folder/"sealed.json").read_text())
                assert [fields[s,a]for a in ARMS]==[{k:str(v)for k,v in r.items()}for r in records]
                src=root/tag/f"direct/results/panel_{s}.csv"if mode=="direct"else d/f"{tag}_inner_{s}.csv"
                assert [r for r in values if r["scene"]==s]==read(src)
                assert [r for r in info.values()if r["scene"]==s]==read(d/f"{tag}_edits_{s}.csv")
                if mode=="direct":
                    assert [r for (p,m),r in fixed.items()if p==s]==[dict(mode=mode,**t)for t in read(d/f"assay_{tag}_direct_{s}.csv")]
            for a in ARMS:
                t=stats[s,a];q=info[s,a]
                field=fields[s,a]
                assert q["points"]==field["points"]
                assert q["model"]==("none"if a in ARMS[:2]else weights[a.split("_",1)[0]])
                assert int(q["usable"])<=int(q["rays"])
                assert t["valid"]==prior[s,"candidate"]["valid"]
                assert int(t["net"])==int(t["gained"])-int(t["harmed"])
                if a in ARMS[:2]:
                    assert all(t[k]==prior[s,a][k]for k in ("ok10","ok2","miss","sse","obj3_hit","obj7_hit"))
                if root:
                    assert sha(folder/(a+".sgx"))==field["field"]
        for family,idx,narrow,keys in (("M",stats,fixed,ARMS),("L",prior,before,[k+"_"+v for k in SIMPLE for v in ("direct","calibrated","guard")])):
            for a in keys:
                def sm(k,arm=a):
                    return sum(int(idx[s,arm][k])for s in names)
                def avg(k):
                    return round(mean(float(idx[s,a][k])for s in names),5)
                shape=[]
                if mode=="direct":
                    assert sum(int(narrow[s,a]["r3_n"])for s in names)==1214
                    assert sum(int(narrow[s,a]["r7_n"])for s in names)==5870
                    shape=[sum(int(narrow[s,a][k])for s in names)for k in ("r3_shape","r7_shape","r3_center")]
                print(mode,family,a,sm("obj3_hit"),sm("obj7_hit"),*shape,
                      sm("miss")-sm("miss","candidate"),sm("close")-sm("close","candidate"),
                      avg("ok10_pct"),avg("ok2_pct"),avg("lpips"))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("seed",type=int,choices=SEEDS)
    cli.add_argument("--maps",action="store_true")
    cli.add_argument("--live",action="store_true")
    opt=cli.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    d=root/"results"if root else PUBLIC
    learned(d,root,opt.seed)
    if opt.maps:
        maps(d,root,opt.seed)
