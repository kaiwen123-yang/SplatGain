"""Recompute paired changes after averaging model seeds for each recording."""
import argparse
from itertools import product
from math import isfinite,log10
from statistics import mean
from experiments.v9_check import HERE,table,index,emit
from experiments.v9_measure_check import value,average,METRICS,LOWER
from experiments.v9_partition_check import MODELS,SEEDS,verify as training
from experiments.v9_witness_check import SEGMENTS,groups

STATIC=("empty","incumbent","incoming","adjusted","analytic","stationary")
TEST=("mute","reverse","exchange","zero","wrong","no_adjust","equal")
KINDS=(*STATIC,*MODELS,*TEST)
NAMES=(*STATIC,*(k+"_"+n for n in SEEDS for k in (*MODELS,*TEST)))
READS=("core","tight")


def verify_writes(entries):
    for (s,a),q in entries.items():
        ref=entries[s,"empty"]
        count=int(q["slots"])
        assert 0<count<=8192 and int(q["size"])==72+20*(count+2)
        assert all(q[k]==ref[k]for k in ("slots","size","paired","base_bytes"))
        assert 0<=int(q["active"])<=count
        assert int(q["active"])==sum(int(q[k])for k in ("retained","new","adjusted"))
        assert int(q["adjusted"])<=int(q["paired"])
        assert 0<=int(q["rotated"])<=int(q["turns"])<=int(q["new"])+int(q["adjusted"])
        if a in STATIC or a.startswith("zero_"):
            if a!="analytic":
                assert q["turns"]=="0"
        if a=="empty":
            assert int(q["active"])==0
        if a=="adjusted":
            assert int(q["active"])==count and q["adjusted"]==q["paired"]
        if a=="incumbent":
            assert q["retained"]==ref["removed"]and q["removed"]=="0"
        if a.startswith("equal_"):
            assert q["active"]==entries[s,"conditional_"+a.split("_")[-1]]["active"]
        if a.startswith("no_adjust_"):
            assert q["adjusted"]=="0"


def verify_score(r,ref):
    for q in ("views","valid","r3_n","r7_n","edge","long_n"):
        assert r[q]==ref[q]
    assert all(isfinite(float(v))for k,v in r.items()if k not in ("scene","path","sensor","arm","reader"))
    assert int(r["ok10"])-int(ref["ok10"])==int(r["gain"])-int(r["harm"])
    assert int(r["close"])-int(ref["close"])==int(r["new_near"])-int(r["repaired_near"])
    assert int(r["ok10"])+int(r["close"])+int(r["distant"])==int(r["hits"])
    assert int(r["hits"])+int(r["miss"])==int(r["valid"])
    assert int(r["gain"])+int(r["harm"])<=int(r["changed"])<=int(r["valid"])
    assert int(r["ok2"])<=int(r["ok10"]) and int(r["valid_sse"])<=int(r["sse"])
    assert all(int(r[k+"_hit"])<=int(r[k+"_n"])for k in ("r3","r7"))
    for name,n,k in (("psnr",int(r["views"])*640*480,"sse"),("known_psnr",int(r["valid"]),"valid_sse")):
        assert abs(10*log10(3*n*255**2/int(r[k]))-float(r[name]))<1.e-8


def verify():
    source=training()
    writes=index(table(HERE/"partition_write.csv"),"scene arm",[SEGMENTS,NAMES])
    data=index(table(HERE/"partition_read.csv"),"scene arm reader",[SEGMENTS,NAMES,READS])
    old=index(table(HERE/"strip_read.csv"),"scene arm reader")
    verify_writes(writes)
    for (s,a),q in writes.items():
        assert q["slots"]==source[s,]["options"]and q["paired"]==source[s,]["matched"]
        assert int(q["changed"])<=int(q["either"])<=int(q["slots"])
        assert 0<=float(q["mean_logit"])<=float(q["peak_logit"])+1.e-7
        if a.startswith("conditional_")or a in STATIC:
            assert int(q["either"])==0
    for (s,a,m),v in data.items():
        base=old[s,"base","band_ray"]
        verify_score(v,base)
        if a=="empty":
            assert all(v[k]==base[k]for k in ("r3_hit","r7_hit","ok2","ok10","sse","miss","close"))
    print("supplement files",len(writes),"readbacks",len(data))
    return writes,data


def alternatives(a):
    return (a,)if a in STATIC else tuple(a+"_"+j for j in SEEDS)


def grouped(data,s,a,m,k):
    return average(value(data[s,arm,m],k)for arm in alternatives(a))


def report(writes,data,splits):
    for name,scenes in splits:
        for m,a in product(READS,KINDS):
            arms=alternatives(a)
            stats=[data[s,k,m]for s,k in product(scenes,arms)]
            now=[writes[s,k]for s,k in product(scenes,arms)]
            yield dict(group=name,reader=m,method=a,conditions=len(scenes),models=len(arms),
                       **{k:average(value(r,k)for r in stats)for k in METRICS},
                       **{k:sum(int(r[k])for r in stats)/len(arms)for k in
                          ("gain","harm","new_near","repaired_near","changed","r3_hit","r7_hit")},
                       **{k:sum(int(r[k])for r in now)/len(arms)for k in
                          ("active","retained","new","adjusted","removed","turns","size")})


def effects(data,splits):
    for group,scenes in splits:
        for m,a in product(READS,KINDS):
            if a=="conditional":
                continue
            for k in METRICS:
                items=[]
                for s in scenes:
                    x=grouped(data,s,"conditional",m,k)
                    y=grouped(data,s,a,m,k)
                    if x!=""and y!="":
                        items.append((s,x-y))
                sign=-1 if k in LOWER else 1.
                omit=[average(d for t,d in items if t!=s)for s,_ in items]if len(items)>1 else[]
                yield dict(group=group,reader=m,other=a,metric=k,paired=len(items),delta=average(q for _,q in items),
                           wins=sum(q*sign>0 for _,q in items),losses=sum(q*sign<0 for _,q in items),
                           leave_min=min(omit,default=""),leave_max=max(omit,default=""))


def changes(writes):
    for name,scenes,src in groups():
        if src!="write":
            continue
        for k in (*MODELS,*TEST):
            vals=[writes[s,k+"_"+n]for s,n in product(scenes,SEEDS)]
            yield dict(group=name,other=k,entries=len(vals),slots=sum(int(v["slots"])for v in vals),
                       changed=sum(int(v["changed"])for v in vals),either=sum(int(v["either"])for v in vals),
                       mean_logit=mean(float(v["mean_logit"])for v in vals),
                       max_logit=max(float(v["peak_logit"])for v in vals))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    w,r=verify()
    split=[(j,x)for j,x,s in groups()if s=="write"]
    emit("partition_summary",report(w,r,split),a.check)
    emit("partition_effect",effects(r,split),a.check)
    emit("partition_changes",changes(w),a.check)
