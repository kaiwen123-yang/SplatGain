"""Separate true motion of the writing cameras, intervention consistency and final reconstruction."""
import argparse
import csv
import io
from itertools import product
from math import isfinite
from experiments.v9_psnr import pooled_psnr
from statistics import mean

from experiments.v8_check import HERE,index,table
from experiments.v8_ray_check import SEEDS,LAPS,check
from experiments.v8_cost_check import QUALITY
from experiments.v8_residual_check import domain

KINDS=("joint","plain","outer","pool","gap","single","unpaired")
TRAINED=tuple(f"{k}_{n}"for n in SEEDS for k in KINDS)
CONTROLS=("camera","surface","reverse","wrongcamera","omit_owner","fixed","mute","swap","misplace",
          "transpose","nobias","newonly","oldonly","longer","repeat")
NAMES=("separate","analytic","irls","initial",*TRAINED,*CONTROLS)
CASES=("natural","offset")
MODES=("translation_mm","rotation_mrad","increment_mm","increment_mrad","response_mm","response_mrad")


def verify():
    scenes=tuple(v["scene"]for v in table(HERE/"birth_data.csv")if not v["scene"].startswith("fit")and v["mode"]=="natural")
    assert len(scenes)==25 and not set(scenes).intersection(r["scene"]for r in table(HERE/"prospective_data.csv"))
    inputs=index(table(HERE/"birth_data.csv"),"scene mode")
    assert len(inputs)==182
    history=index(table(HERE/"joint_pose.csv"),"kind seed epoch",[KINDS,SEEDS,tuple(map(str,range(1,9)))])
    for (k,n,i),v in history.items():
        assert int(v["step"])==int(i)*60 and int(v["params"])==42620266
        assert all(isfinite(float(x))for key,x in v.items()if key!="kind")
    writes=index(table(HERE/"joint_motion.csv"),"scene condition arm",[scenes,CASES,NAMES])
    records=index(table(HERE/"joint_motion_score.csv"),"scene condition arm",[scenes,CASES,("compact",*NAMES)])
    anchors={r["scene"]:r for r in table(HERE/"residual_score.csv")if r["arm"]=="compact"}
    for s,c in product(scenes,CASES):
        info=inputs[s,c]
        sub={(s,a):{k:v for k,v in records[s,c,a].items()if k!="condition"}for a in ("compact",*NAMES)}
        check(sub,s,("compact",*NAMES),anchors[s])
        for a in NAMES:
            w=writes[s,c,a]
            assert w["cameras"]==info["live"] and w["active"]==info["active"]
            assert int(w["points"])==int(info["old"])+int(info["new"])
            if a!="omit_owner":
                assert float(w["source_max_m"])<.0001
            assert all(isfinite(float(v))for k,v in w.items()if k not in ("scene","condition","arm"))
            if a=="separate":
                assert float(w["increment_mm"])<.00001
                assert abs(float(w["translation_mm"])-(20. if c=="offset" else 0.))<.005
                assert abs(float(w["rotation_mrad"])-(10. if c=="offset" else 0.))<.005
            assert int(records[s,c,a]["ok10"])-int(records[s,c,"separate"]["ok10"])==(
                int(records[s,c,a]["vs_fix"])-int(records[s,c,a]["vs_break"]))
    return scenes,writes,records


def aggregate(scenes,writes,records):
    groups={d:[s for s in scenes if domain(s)==d]for d in ("TUM","ETH3D","scans","corridor")}
    groups["public"]=[s for s in scenes if s not in LAPS]
    for k,sites in groups.items():
        for c,a in product(CASES,NAMES):
            v=[records[s,c,a]for s in sites]
            w=[writes[s,c,a]for s in sites]
            def count(f):
                return sum(int(r[f])for r in v)
            def quality(f):
                if k!="corridor":
                    return mean(float(r[f])for r in v)
                if f.endswith("_pct"):
                    return 100.*count(f[:-4])/count("valid")
                if f=="psnr":
                    return pooled_psnr(count("channels"),count("sse"))
                return sum(float(r[f])*int(r["views"])for r in v)/count("views")
            yield dict(group=k,condition=c,arm=a,scenes=len(sites),views=count("views"),valid=count("valid"),
                    fixed=count("vs_fix"),damaged=count("vs_break"),
                    **{f:mean(float(x[f])for x in w)for f in MODES},
                    **{f:quality(f)for f in QUALITY})


def differences(scenes,writes,records):
    sites=[s for s in scenes if s not in LAPS]
    for baseline in (*KINDS[1:],"separate","analytic","irls","initial",*CONTROLS):
        seeds=SEEDS if baseline not in CONTROLS else ("11",)
        for c in CASES:
            for metric in (*QUALITY,*MODES):
                data=records if metric in QUALITY else writes
                def change(s,n):
                    other=f"{baseline}_{n}" if baseline in KINDS else baseline
                    return float(data[s,c,"joint_"+n][metric])-float(data[s,c,other][metric])
                by_site={s:mean(change(s,n)for n in seeds)for s in sites}
                by_seed=[mean(change(s,n)for s in sites)for n in seeds]
                leave=[mean(y for s,y in by_site.items()if s!=j)for j in sites]
                yield dict(condition=c,control=baseline,seeds=len(seeds),metric=metric,delta=mean(by_seed),
                         positive=sum(x>0. for x in by_site.values()),negative=sum(x<0. for x in by_site.values()),
                         min_seed=min(by_seed),max_seed=max(by_seed),omit_min=min(leave),omit_max=max(leave))


def output(name,iterator,test):
    rows=list(iterator)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    f=HERE/(name+".csv")
    if test:
        assert f.read_text(encoding="utf8")==buf.getvalue()
    else:
        f.write_bytes(buf.getvalue().encode())
    print(name,len(rows))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    obs=verify()
    output("joint_motion_summary",aggregate(*obs),args.check)
    output("joint_motion_effect",differences(*obs),args.check)
