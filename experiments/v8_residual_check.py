"""Recompute protected comparisons from numerical aggregates. No source imagery or CUDA needed."""
import argparse
import csv
import io
import math
from experiments.v9_psnr import pooled_psnr
from itertools import product
from statistics import mean,median
from experiments.v8_check import HERE,ROOT,table,index
from experiments.v8_cost_check import QUALITY,LOWER
from experiments.v8_ray_check import KINDS,SEEDS,LAPS,check

METHODS=("joint","plain","outer","pool","quadratic","pool_native","odds","unprotected")
OLDER=tuple("prior_"+k for k in KINDS)
CONTROLS=("fixed","mute","swap","misplace","independent","transpose","nobias","open",
          "unbounded","longer","repeat","newonly","oldonly")
REFERENCES=("compact","separate","shape","identity")
ARMS=(*REFERENCES,*(f"{k}_{n}"for k,n in product(OLDER+METHODS,SEEDS)),*CONTROLS)
assert len(ARMS)==len(set(ARMS))==53


def domain(s):
    if s in LAPS:
        return "corridor"
    if s.startswith(("1_","2_","3_")):
        return "TUM"
    if s.startswith(("cables","plant","sfm")):
        return "ETH3D"
    return "scans"


def audit():
    inputs=index(table(HERE/"protected_data.csv"),"scene")
    assert len(inputs)==91
    scenes=tuple(s for s, in inputs if not s.startswith("fit"))
    assert [sum(domain(s)==d for s in scenes)for d in ("TUM","ETH3D","scans","corridor")]==[7,6,9,3]
    colors=index(table(HERE/"protected_color.csv"),"scene",[[s for s,in inputs]])
    for key,r in inputs.items():
        c=colors[key]
        assert c["groups"]==r["groups"] and c["frames"]==r["frames"]
        assert int(c["bytes"])==148+20*(int(r["old"])+int(r["new"]))
        for bank in ("old","new"):
            assert 0<int(r["used_"+bank])<=int(r[bank])
            assert 0<=int(c[bank+"_color"])<=int(r[bank])
    epochs=tuple(map(str,range(1,9)))
    histories=index(table(HERE/"residual_fit.csv"),"kind seed epoch",[METHODS,SEEDS,epochs])
    for (_,_,epoch),row in histories.items():
        assert int(row["params"])==42620266 and int(row["step"])==int(epoch)*60
        assert all(math.isfinite(float(v))for k,v in row.items()if k!="kind")
        assert float(row["grad"])>0 and float(row["elapsed"])>0
    written=index(table(HERE/"residual_write.csv"),"scene arm",[scenes,ARMS[1:]])
    result=index(table(HERE/"residual_score.csv"),"scene arm",[scenes,ARMS])
    prior={r["scene"]:r for f in (ROOT/"v6/direct_pair.csv",HERE/"additional_score.csv")
           for r in table(f)if r["arm"]=="compact"}
    for s in scenes:
        check(result,s,ARMS,prior[s])
        for a in ARMS[1:]:
            rec=written[s,a]
            assert rec["size"]==colors[s,]["bytes"] and rec["groups"]==colors[s,]["groups"]
            assert all(math.isfinite(float(v))for k,v in rec.items()if k not in ("scene","arm"))
            assert 0<=int(rec["over_limit"])<=2*int(rec["groups"])
            for bank in ("old","new"):
                for what in ("shape","rgb","moved"):
                    assert 0<=int(rec[bank+"_"+what])<=int(inputs[s,][bank])
        for key in ("ok2","ok10","miss","close","distant","obj3_hit","obj7_hit","r3_hit","r7_hit"):
            assert result[s,"separate"][key]==result[s,"shape"][key]
        for a in ("separate","identity"):
            assert int(written[s,a]["old_moved"])+int(written[s,a]["new_moved"])==0
    return result,written,histories,scenes


def label(method,n):
    return method if method in REFERENCES+CONTROLS else f"{method}_{n}"


def compare(records,scenes):
    public=[s for s in scenes if s not in LAPS]
    for method in (*REFERENCES,*OLDER,*METHODS,*CONTROLS):
        seeds=("11",) if method in CONTROLS else SEEDS
        for key in QUALITY:
            def change(s,n):
                return float(records[s,"odds_"+n][key])-float(records[s,label(method,n)][key])
            changes={s:mean(change(s,n)for n in seeds)for s in public}
            by_seed=[mean(change(s,n)for s in public)for n in seeds]
            drop=[mean(y for w,y in changes.items()if w!=s)for s in public]
            by_domain={d:mean(v for s,v in changes.items()if domain(s)==d)for d in ("TUM","ETH3D","scans")}
            sign=-1 if key in LOWER else 1
            yield dict(control=method,metric=key,seeds=len(seeds),lower=int(sign<0),
                       delta=mean(changes.values()),median=median(changes.values()),
                       wins=sum(x*sign>0 for x in changes.values()),losses=sum(x*sign<0 for x in changes.values()),
                       min_seed=min(by_seed),max_seed=max(by_seed),omit_min=min(drop),omit_max=max(drop),
                       family_mean=mean(by_domain.values()),**by_domain)


def revisit(rows,arm):
    chosen=[rows[s,arm]for s in LAPS]
    def total(key):
        return sum(int(v[key])for v in chosen)
    assert total("valid")==182225898 and total("views")==1158 and total("lost")==6
    scores={k+"_pct":100.*total(k)/total("valid")for k in ("ok10","ok2","miss","close","distant")}
    scores["psnr"]=pooled_psnr(total("channels"),total("sse"))
    for k in ("ssim","lpips"):
        scores[k]=sum(float(v[k])*int(v["views"])for v in chosen)/total("views")
    return scores


def summary(rows,scenes):
    public=[s for s in scenes if s not in LAPS]
    for arm in ARMS:
        for group in ("public","TUM","ETH3D","scans","corridor"):
            if group=="corridor":
                scores=revisit(rows,arm)
                items=[rows[s,arm]for s in LAPS]
            else:
                items=[rows[s,arm]for s in public if group=="public" or domain(s)==group]
                scores={k:mean(float(v[k])for v in items)for k in QUALITY}
            counts={k:sum(int(v[k])for v in items)for k in ("views","valid","vs_fix","vs_break",
                      "r3_n","r3_hit","r7_n","r7_hit","obj3_n","obj3_hit","obj7_n","obj7_hit")}
            yield dict(group=group,arm=arm,sequences=len(items),**scores,**counts)


def save(items,name,check_only):
    f=HERE/(name+".csv")
    data=list(items)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    payload=buf.getvalue().encode()
    if check_only:
        assert f.read_bytes()==payload
    else:
        f.write_bytes(payload)
    print(name,len(data))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    rows,files,history,sites=audit()
    print("verified",len(rows),len(files),len(history),len(sites))
    save(compare(rows,sites),"protected_effects",args.check)
    save(summary(rows,sites),"protected_summary",args.check)
