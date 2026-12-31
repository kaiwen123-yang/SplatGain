"""Reconcile both historical GOFusion returns against each fresh high-resolution map."""
import argparse
from itertools import product
from math import isfinite,log10
from statistics import mean

from experiments.v8_check import HERE,index,table
from experiments.v8_color_clock_check import TUM
from experiments.v8_joint_check import output

LEVEL={"160":"low","320":"half","640":"full"}
OWN=("base","odds","vector","mean","fit")
ARMS=OWN+("go0","go1")
READS=("expected","band_ray")
COMMON=tuple(s for s in TUM if s!="1_desk2")
METRICS=("ok10","ok2","miss","close","distant","edge10","r3","r7","psnr","known_psnr","ssim","lpips")
LOWER={"miss","close","distant","lpips"}


def verify():
    maps=index(table(HERE/"real_grid.csv"),"scene width arm",[TUM,LEVEL,ARMS])
    scores=index(table(HERE/"real_grid_read.csv"),"scene width arm reader")
    assert len(scores)==164
    prev=HERE.parent/"v7"
    capture=index(table(prev/"resolution_inputs.csv"),"scene level")
    clock=index(table(prev/"resolution_external.csv"),"scene level rep")
    trusted=index(table(prev/"resolution_views.csv"),"scene arm")
    for (s,w,a),m in maps.items():
        level=LEVEL[w]
        assert capture[s,level]["writes"]==m["writes"]
        failed=s=="1_desk2"and w=="640"and a.startswith("go")
        assert (m["valid"]=="0")==failed
        if a.startswith("go"):
            q=clock[s,level,a[-1]]
            assert all(q[k]==m[k] for k in ("scene","status","writes","points","valid"))
            assert all(q[k]==capture[s,level][k]for k in ("camera","sensor"))
            assert q["paired"]==m["returned"]
        else:
            assert int(m["points"])==int(maps[s,w,"base"]["points"])>0
            n=int(m["points"])
            addon=(49+9*n if a not in ("base","odds")else 0)+(18476 if a in ("mean","fit")else 0)
            assert int(m["size"])==148+20*n+addon
            assert (int(m["groups"])==0)==(a=="base")
            assert isfinite(float(m["equation"])) and float(m["equation"])>=0.
            # Keep the historical violation and require it to be named. Its numerical
            # follow-up replays a fresh matched pair, never overwrites this record.
            assert (float(m["equation"])>.001)==((s,w)==("1_desk2","640")and a!="base")
            if a!="base":
                assert m["equation"]==maps[s,w,"odds"]["equation"]
        if failed:
            assert (m["returned"],m["writes"],m["status"])==("77","78","-6")
            assert not any((s,w,a,k)in scores for k in READS)
            continue
        assert m["valid"]=="1" and m["returned"]==m["writes"] and m["status"]=="0"
        for k in READS:
            r=scores[s,w,a,k]
            assert all(isfinite(float(v))for t,v in r.items() if t not in ("scene","arm","reader"))
            assert int(r["ok10"])+int(r["close"])+int(r["distant"])==int(r["hits"])
            assert int(r["hits"])+int(r["miss"])==int(r["valid"])
            assert 0<=int(r["ok2"])<=int(r["ok10"]) and 0<=int(r["r3_hit"])<=int(r["r3_n"])
            assert 0<=int(r["r7_hit"])<=int(r["r7_n"]) and 0<=int(r["edge10"])<=int(r["edge"])
            assert 0<int(r["valid_sse"])<=int(r["sse"])
            for col,n,e in (("psnr",int(r["views"])*640*480,"sse"),("known_psnr",int(r["valid"]),"valid_sse")):
                assert abs(float(r[col])-10.*log10(n*3*255**2/int(r[e])))<1.e-8
            raw=scores[s,w,a,"expected"]
            assert int(r["gain"])-int(r["harm"])==int(r["ok10"])-int(raw["ok10"])
            assert all(r[t]==raw[t]for t in ("views","sse","valid_sse","psnr","ssim","lpips","miss"))
            assert all(r[t]==scores[s,"160","base",k][t]for t in ("views","valid","edge","r3_n","r7_n"))
            if a in ("vector","mean","fit"):
                assert all(r[t]==scores[s,w,"odds",k][t]for t in r if t not in (
                    "arm","psnr","known_psnr","ssim","lpips","sse","valid_sse"))
            if a.startswith("go") and k=="expected":
                t=trusted[s,level+"_go_"+a[-1]]
                assert all(t[q]==r[q]for q in ("valid","hits","views"))
                assert abs(float(t["psnr"])-float(r["psnr"]))<1.e-5
                assert abs(float(t["ok10_pct"])-100.*int(r["ok10"])/int(r["valid"]))<1.e-5
    return maps,scores


def metric(r,name):
    if name in ("psnr","ssim","lpips","known_psnr"):
        return float(r[name])
    p,k=(name+"_hit",name+"_n")if name in ("r3","r7")else (name,"edge"if name=="edge10"else"valid")
    return 100.*int(r[p])/int(r[k])


def groups():
    for w,k in product(LEVEL,READS):
        yield "paired",w,k,TUM if w!="640"else COMMON
        yield "common",w,k,COMMON
        yield "ours",w,k,TUM


def series(scores,s,w,k,a):
    items=(a,) if a!="go" else ("go0","go1")
    return {m:mean(metric(scores[s,w,x,k],m)for x in items)for m in METRICS}


def summary(maps,scores):
    for group,w,k,scenes in groups():
        for a in OWN+(()if group=="ours"else ("go",)):
            arm=(a,) if a!="go" else ("go0","go1")
            rows=[series(scores,s,w,k,a)for s in scenes]
            result={m:mean(q[m]for q in rows)for m in METRICS}
            sizes=[maps[s,w,j]for s in scenes for j in arm]
            yield dict(group=group,width=w,reader=k,arm=a,segments=len(scenes),files=len(sizes),
                        writes=sum(int(maps[s,w,"base"]["writes"])for s in scenes),
                        views=sum(int(scores[s,w,"base",k]["views"])for s in scenes),
                        mean_bytes=mean(int(t["size"])for t in sizes),mean_points=mean(int(t["points"])for t in sizes),**result)


def effects(maps,scores):
    for group,w,k,scenes in groups():
        pairs=(("odds","base"),("vector","odds"),("mean","vector"),("fit","vector"),("fit","mean"))
        if group!="ours":
            pairs+=(("vector","go"),("fit","go"))
        for a,b in pairs:
            rows=[(series(scores,s,w,k,a),series(scores,s,w,k,b))for s in scenes]
            for m in METRICS:
                delta=[v[m]-r[m]for v,r in rows]
                sign=-1 if m in LOWER else 1
                yield dict(group=group,width=w,reader=k,arm=a,reference=b,metric=m,delta=mean(delta),
                           wins=sum(v*sign>0. for v in delta),losses=sum(v*sign<0. for v in delta),
                           low=min(delta),high=max(delta))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    values=verify()
    output("real_grid_summary",summary(*values),args.check)
    output("real_grid_effect",effects(*values),args.check)
