"""Compare identical admitted TUM timestamps and retain the missing-mocap sensitivity."""
import argparse
from itertools import product
from math import isfinite,log10
from statistics import mean
from experiments.v9_check import HERE,OLD,table,index,emit
from experiments.v8_real_grid_check import TUM,COMMON,METRICS,LOWER,metric

W=("160","640")
CLOCKS=("tracker","rgb","depth")
OWN=("base","odds","vector","context","mass")
ARMS=(*OWN,"go")
READS=("expected","band_ray")


def verify():
    write=index(table(HERE/"pose_write.csv"),"scene width pose arm",[TUM,W,CLOCKS,OWN])
    ext=index(table(HERE/"pose_go.csv"),"scene",[[f"{s}_{p}_{w}"for s,p,w in product(TUM,CLOCKS,W)]])
    ready=index(table(HERE/"pose_read.csv"),"scene width pose arm reader",[TUM,W,CLOCKS,ARMS,READS])
    prior=index(table(OLD/"real_grid.csv"),"scene width arm")
    seen=index(table(OLD/"real_grid_read.csv"),"scene width arm reader")
    for s,p,w in product(TUM,CLOCKS,W):
        ex=ext[f"{s}_{p}_{w}",]
        admitted=int(prior[s,w,"base"]["writes"])-int(s=="1_desk2")
        assert ex["exact"]==ex["complete"]==ex["clean"]==ex["valid"]=="1" and ex["status"]=="0"
        assert admitted==int(ex["reported"])==int(ex["keyframes"])==int(ex["writes"])
        assert max(float(ex[t])for t in ("max_m","max_rad"))<1.e-6
        for a in OWN:
            v=write[s,w,p,a]
            assert int(v["writes"])==admitted and int(v["removed"])==int(s=="1_desk2")
            assert float(v["max_error"])<=.001
            assert 0<=int(v["extended"])<=int(v["retried"])<=int(v["calls"])
            n=int(v["points"])
            assert int(v["size"])==148+20*n+(49+9*n if a not in ("base","odds")else 0)+(18476 if a in ("context","mass")else 0)
    for (s,w,p,a,m),q in ready.items():
        assert all(isfinite(float(v)) for k,v in q.items()if k not in ("scene","pose","arm","reader"))
        raw=seen[s,w,"base",m]
        assert all(q[k]==raw[k]for k in ("valid","views","edge","r3_n","r7_n"))
        assert int(q["valid"])==sum(int(q[k])for k in ("ok10","miss","close","distant"))
        assert int(q["hits"])+int(q["miss"])==int(q["valid"])
        assert int(q["ok10"])-int(ready[s,w,p,a,"expected"]["ok10"])==int(q["gain"])-int(q["harm"])
        assert int(q["ok2"])<=int(q["ok10"]) and int(q["r3_hit"])<=int(q["r3_n"])
        for field,count,sse in (("psnr",640*480*int(q["views"]),"sse"),("known_psnr",int(q["valid"]),"valid_sse")):
            assert abs(float(q[field])-10.*log10(3*count*255**2/int(q[sse])))<1.e-7
        if a in ("context","vector"):
            assert all(q[k]==ready[s,w,p,"odds",m][k]for k in q if k not in (
                  "arm","sse","valid_sse","psnr","known_psnr","ssim","lpips"))
    print("files",len(write),len(ext),"readouts",len(ready))
    return ready


def cohorts():
    yield "all",TUM
    yield "same",COMMON
    yield "removed",("1_desk2",)


def summary(data):
    for g,scenes in cohorts():
        for w,p,a,m in product(W,CLOCKS,ARMS,READS):
            r=[data[s,w,p,a,m]for s in scenes]
            yield dict(group=g,width=w,pose=p,arm=a,reader=m,scenes=len(scenes),views=sum(int(v["views"])for v in r),
                       **{k:mean(metric(v,k)for v in r)for k in METRICS})


def effects(data):
    for g,scenes in cohorts():
        for w,a,m in product(W,ARMS,READS):
            for p,q in (("depth","tracker"),("rgb","tracker"),("depth","rgb")):
                for k in METRICS:
                    changes=[metric(data[s,w,p,a,m],k)-metric(data[s,w,q,a,m],k)for s in scenes]
                    sign=-1. if k in LOWER else 1.
                    yield dict(group=g,width=w,arm=a,reader=m,pose=p,reference=q,metric=k,delta=mean(changes),
                               wins=sum(x*sign>0 for x in changes),losses=sum(x*sign<0 for x in changes),
                               low=min(changes),high=max(changes))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    r=verify()
    emit("pose_summary",summary(r),a.check)
    emit("pose_effect",effects(r),a.check)
