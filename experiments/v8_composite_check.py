"""Aggregate fixed-field appearance effects, keeping each scene and range source identifiable."""
import argparse
from itertools import product
from math import log10,isfinite
from statistics import mean

from experiments.v8_check import HERE,index,table
from experiments.v8_color_clock_check import TUM
from experiments.v8_grid_check import PRIMARY,WIDTHS
from experiments.v8_joint_check import output

LAPS=("lap1","lap2","lap3")
GROUPS={"fr1":TUM,"corridor":LAPS,"clean":tuple(v for v in PRIMARY if "_clean_"in v),
        "noise":tuple(v for v in PRIMARY if "_noise_"in v),"intact":PRIMARY}
CASES=tuple(product(PRIMARY,WIDTHS))+tuple((s,"160")for s in TUM+LAPS)
RULES=("mix","old","new","conditional","union","over","missing","mass")
ZONES=("both_close","both_split","old_only","new_only","empty","lost")


def verify():
    rows=index(table(HERE/"composite.csv"),"scene width arm")
    bins=index(table(HERE/"composite_regions.csv"),"scene width region")
    grid=index(table(HERE/"grid_read.csv"),"scene width spacing arm reader")
    local=index(table(HERE/"color_clock_score.csv"),"scene arm")
    laps=index(table(HERE/"radiance_score.csv"),"scene arm")
    assert len(rows)==len(CASES)*len(RULES) and len(bins)==len(CASES)*len(ZONES)
    for s,w in CASES:
        r=(local[s,"vector_1"] if s in TUM else laps[s,"unit_3"] if s in LAPS else grid[s,w,"4","vector","expected"])
        areas=[bins[s,w,u]for u in ZONES]
        total=lambda k:sum(int(a[k])for a in areas)
        assert total("pixels")*3==int(r["channels"])and total("valid")==int(r["valid"])
        for a in areas:
            assert 0<=int(a["edges"])<=int(a["valid"])<=int(a["pixels"])
            assert all(0<=int(a[k])<=int(a["pixels"])*3*255**2 for k in RULES)
        for k in RULES:
            x=rows[s,w,k]
            assert all(x[t]==r[t]for t in ("views","channels","valid","ok10"))
            assert int(x["sse"])==total(k)>=int(x["edge_sse"])>=0
            assert int(x["edge_sse"])<=3*255**2*total("edges")
            assert all(isfinite(float(v))for t,v in x.items() if t not in ("scene","arm"))
            assert abs(float(x["psnr"])-10*log10(255**2*int(x["channels"])/int(x["sse"])))<1.e-8
            if k=="mix":
                assert x["sse"]==r["sse"]
                assert all(abs(float(r[t])-float(x[t]))<2.e-6 for t in ("ssim","lpips"))
            if k in ("new","old","missing","mass"):
                assert all(v[k]==v["mix"]for v in areas if v["region"] in ("old_only","empty","lost"))
            if k=="missing":
                assert all(v[k]==v["mix"]for v in areas if v["region"]!="new_only")
    return rows,bins


def groups():
    for g,scenes in GROUPS.items():
        for w in (("160",)if g in ("fr1","corridor")else WIDTHS):
            yield g,scenes,w


def summary(rows,bins):
    for g,scenes,w in groups():
        for a in RULES:
            m=[rows[s,w,a]for s in scenes]
            y=[rows[s,w,"mix"]for s in scenes]
            p=dict(group=g,width=w,arm=a,maps=len(m),views=sum(int(u["views"])for u in m))
            for k in ("psnr","ssim","lpips","sse","edge_sse"):
                values=[float(x[k])for x in m]
                d=[i-float(j[k]) for i,j in zip(values,y,strict=True)]
                sign=1 if k in ("psnr","ssim")else -1
                p.update({k:mean(values),k+"_difference":mean(d),k+"_wins":sum(t*sign>0 for t in d)})
            yield p


def areas(rows,bins):
    for g,scenes,w in groups():
        for a in ZONES:
            z=[bins[s,w,a]for s in scenes]
            y=[rows[s,w,"mix"]for s in scenes]
            pct=lambda k,t:mean(100*int(i[k])/int(j[t])for i,j in zip(z,y,strict=True))
            yield dict(group=g,width=w,region=a,maps=len(z),pixel_share=3*pct("pixels","channels"),
                       sse_share=pct("mix","sse"),valid_share=pct("valid","valid"),
                       **{q+"_share":pct(q,"sse")for q in RULES if q!="mix"})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    v=verify()
    output("composite_summary",summary(*v),opts.check)
    output("composite_parts",areas(*v),opts.check)
