"""Separate evidence on registered depths, no-depth colours and completed outputs."""
import argparse
from math import isfinite,log10
from statistics import mean
from experiments.v8_check import HERE,table,index
from experiments.v8_composite_check import groups,CASES,TUM,LAPS
from experiments.v8_joint_check import output

TABLES=("constant","mean","fit","cross","measured")
RULES=("mix",*TABLES,"opposite")
COST=18476
METRICS=("psnr","known_psnr","ssim","lpips")
COLOURS=("psnr","ssim","lpips")


def verify():
    ledger=index(table(HERE/"unranged.csv"),"scene width arm")
    r=index(table(HERE/"unranged_read.csv"),"scene width arm")
    original=index(table(HERE/"composite.csv"),"scene width arm")
    zones=index(table(HERE/"composite_regions.csv"),"scene width region")
    public=index(table(HERE/"color_clock_score.csv"),"scene arm")
    sim=index(table(HERE/"icl_readers.csv"),"scene model reader")
    assert len(ledger)==len(CASES)*len(TABLES) and len(r)==len(CASES)*len(RULES)+len(CASES)-len(LAPS)
    for s,w in CASES:
        ref=r[s,w,"mix"]
        prev=original[s,w,"mix"]
        empty=zones[s,w,"empty"]
        assert ref["empty"]==empty["pixels"] and ref["empty_sse"]==empty["mix"]
        assert ref["empty_valid"]==empty["valid"]
        assert all(prev[k]==ref[k]for k in ("views","sse","valid","ok10","edge_sse"))
        base=ledger[s,w,"fit"]
        for arm in TABLES:
            v=ledger[s,w,arm]
            assert int(v["size"])==COST and 0<=int(v["changed"])<=6144
            assert all(v[k]==base[k]for k in ("writes","pixels","unknown","cells","elapsed"))
            assert int(v["pixels"])==int(w)**2*3//4*int(v["writes"])>=int(v["unknown"])>=0
            assert 0<=int(v["cells"])<=6144 and float(v["elapsed"])>0.
            assert float(v["linear_delta"])<=float(v["penalised_delta"])+1.e-7
            if arm in ("fit","cross"):
                assert float(v["penalised_delta"])<1.e-5
            assert float(base["penalised_delta"])<=float(v["penalised_delta"])+1.e-6
        for arm in RULES+(()if s in LAPS else ("go",)):
            v=r[s,w,arm]
            assert all(isfinite(float(t))for k,t in v.items()if k not in ("arm","scene"))
            assert int(v["pixels"])==640*480*int(v["views"])
            assert 0<=int(v["edge_sse"])<=int(v["valid_sse"])<=int(v["sse"])
            assert 0<=int(v["ok2"])<=int(v["ok10"])<=int(v["hit"])-int(v["unmeasured_hit"])<=int(v["valid"])
            assert all(ref[k]==v[k]for k in ("views","valid","empty","empty_valid"))
            if arm!="go":
                assert all(ref[k]==v[k]for k in ("hit","ok2","ok10","unmeasured_hit"))
            else:
                external=public[s,"go_1"] if s in TUM else sim[s,"go"+w,"expected"]
                assert all(external[k]==v[k]for k in ("views","ok10","ok2","valid","sse"))
            for m,e,n in (("psnr","sse","pixels"),("known_psnr","valid_sse","valid")):
                assert abs(10.*log10(3*255**2*int(v[n])/int(v[e]))-float(v[m]))<1.e-8
            n=int(v["pixels"])-int(v["valid"])
            u=int(v["sse"])-int(v["valid_sse"])
            if min(u,n)>0:
                assert abs(10.*log10(3*255**2*n/u)-float(v["unknown_psnr"]))<1.e-8
            else:
                assert u==0 and float(v["unknown_psnr"])==0.
    return r


def summary(rows):
    for g,sites,w in groups():
        for a in RULES+(()if g=="corridor"else ("go",)):
            x=[rows[s,w,a]for s in sites]
            u=[v for v in x if int(v["pixels"])>int(v["valid"]) and int(v["sse"])>int(v["valid_sse"])]
            yield dict(group=g,width=w,arm=a,maps=len(x),views=sum(int(v["views"])for v in x),
               **{k:mean(float(v[k])for v in x)for k in METRICS},unknown_maps=len(u),
               unknown_psnr=mean(float(v["unknown_psnr"])for v in u)if u else "",
               uncovered_sse=sum(int(v["empty_sse"])for v in x),
               unmeasured_hit=sum(int(v["unmeasured_hit"])for v in x),
               unmeasured=sum(int(v["pixels"])-int(v["valid"])for v in x))


def effects(rows):
    for g,sites,w in groups():
        for a in ("mix","constant","mean","cross","measured","opposite")+(()if g=="corridor"else ("go",)):
            for k in METRICS:
                change=[float(rows[s,w,"fit"][k])-float(rows[s,w,a][k])for s in sites]
                sign=-1 if k=="lpips"else 1
                yield dict(group=g,width=w,alternative=a,metric=k,delta=mean(change),
                     wins=sum(b*sign>0. for b in change),losses=sum(b*sign<0. for b in change),
                     minimum=min(change),maximum=max(change))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    r=verify()
    output("unranged_summary",summary(r),args.check)
    output("unranged_effect",effects(r),args.check)
