"""Reconcile every physical rewrite with the original field, measured errors, and element count."""
import argparse
from itertools import product
from math import log10,isfinite
from statistics import mean
from experiments.v8_check import HERE,index,table
from experiments.v8_layers_check import CASES,READS,GROUPS,WIDTHS,TUM
from experiments.v8_joint_check import output
from experiments.v8_real_grid_check import METRICS,LOWER,metric

ARMS=("unchanged","normal","peak","tensor","mass","isotropic","full","rolled")


def verify():
    edits=index(table(HERE/"support_field.csv"),"scene width arm")
    scores=index(table(HERE/"support_field_read.csv"),"scene width arm reader")
    raw=index(table(HERE/"layer_policy.csv"),"scene width arm reader")
    real=index(table(HERE/"real_grid_read.csv"),"scene width arm reader")
    initial=index(table(HERE/"composite.csv"),"scene width arm")
    assert len(edits)==312 and len(scores)==624 and len(table(HERE/"support_read.csv"))==88
    for (s,w),a in product(CASES,ARMS):
        v=edits[s,w,a]
        n=int(v["points"])
        assert n>0 and int(v["size"])==29*n+197
        assert all(isfinite(float(x))for k,x in v.items()if k not in ("scene","arm"))
        assert all(v[k]==edits[s,w,"unchanged"][k] for k in ("points","writes","size","supported","disputed"))
        assert 0<=int(v["disputed"])<=int(v["supported"])<=n
        assert 0<float(v["area"])<=1.001
        if a not in ("normal","full","isotropic","rolled"):
            assert int(v["moved"])==int(v["clipped"])==0
        if a not in ("tensor","mass","full","rolled"):
            assert int(v["rotated"])==0
        if a in ("tensor","normal","unchanged"):
            assert int(v["opacity"])==0
        if a in ("peak","normal","unchanged"):
            assert int(v["resized"])==0
        if a in ("mass","isotropic","rolled"):
            assert abs(float(v["area"])-float(edits[s,w,"full"]["area"]))<.001
        for m in READS:
            x=scores[s,w,a,m]
            anchor=raw[s,w,"supplement",m]
            source=real[s,w,"vector","expected"]if s in TUM else initial[s,w,"mix"]
            assert x["valid"]==source["valid"]==anchor["valid"]
            assert int(x["ok10"])-int(anchor["ok10"])==int(x["fixed"])-int(x["broken"])
            assert all(x[k]==anchor[k]for k in ("views","edge","r3_n","r7_n"))
            assert all(x[k]==scores[s,w,a,"expected"][k]for k in ("sse","valid_sse","ssim","lpips","miss"))
            if a=="unchanged":
                assert x["sse"]==source["sse"] and all(x[k]==anchor[k]for k in (
                     "ok10","ok2","hits","close","miss","distant","r3_hit","r7_hit"))
                assert int(x["fixed"])+int(x["broken"])+int(x["added_close"])==0
            assert int(x["ok10"])+int(x["close"])+int(x["distant"])+int(x["miss"])==int(x["valid"])
            assert 0<=int(x["added_close"])<=int(x["close"])
            assert abs(float(x["psnr"])-10*log10(3*480*640*int(x["views"])*255**2/int(x["sse"])))<1.e-8
            assert abs(float(x["known_psnr"])-10*log10(3*int(x["valid"])*255**2/int(x["valid_sse"])))<1.e-8
    return edits,scores


def sections():
    for group,scenes in GROUPS.items():
        for w,m in product(("160",)if group=="corridor"else WIDTHS,READS):
            yield group,w,m,scenes


def summary(edits,scores):
    for g,w,m,scenes in sections():
        for a in ARMS:
            items=[scores[s,w,a,m]for s in scenes]
            yield dict(group=g,width=w,reader=m,arm=a,files=len(scenes),
                    **{t:mean(metric(x,t) for x in items)for t in METRICS},
                    **{t:sum(int(x[t])for x in items)for t in ("fixed","broken","added_close")},
                    **{t:mean(float(edits[s,w,a][t])for s in scenes)for t in ("shift_mm","area","optical")})


def effects(edits,scores):
    for g,w,m,scenes in sections():
        for a,b in [(v,"unchanged")for v in ARMS[1:]]+[("full","isotropic"),("full","rolled"),("mass","tensor")]:
            for t in ("ok10","ok2","close","miss","r3","r7"):
                delta=[metric(scores[s,w,a,m],t)-metric(scores[s,w,b,m],t) for s in scenes]
                sign=-1 if t in LOWER else 1
                yield dict(group=g,width=w,reader=m,arm=a,reference=b,metric=t,delta=mean(delta),
                     wins=sum(q*sign>0. for q in delta),losses=sum(q*sign<0. for q in delta),
                     low=min(delta),high=max(delta))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    v=verify()
    output("support_field_summary",summary(*v),args.check)
    output("support_field_effect",effects(*v),args.check)
