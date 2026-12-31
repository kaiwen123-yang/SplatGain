"""Compare both algorithms at the same measured resolution with the same camera sequence and depth reader."""
from itertools import product
from math import log10,isfinite
from statistics import mean
import argparse

from experiments.v8_check import HERE,index,table
from experiments.v8_icl_strong_check import PRIMARY,GROUPS,projection,MODES
from experiments.v8_joint_check import output

WIDTHS=("160","320","640")
SPACING=("4","3")
ARMS=("base","odds","vector")
METRICS=("ok10","ok2","close","miss","distant","mesh10","mesh2","r3_pct","r7_pct","psnr","ssim","lpips")
LOWER={"close","miss","distant","lpips"}


def verify():
    ledger=index(table(HERE/"grid.csv"),"scene width spacing arm",[PRIMARY,WIDTHS,SPACING,ARMS])
    rows=index(table(HERE/"grid_read.csv"),"scene width spacing arm reader",[PRIMARY,WIDTHS,SPACING,ARMS,MODES])
    external=index(table(HERE/"icl_readers.csv"),"scene model reader")
    meta={r["scene"]:r for r in table(HERE/"icl_go.csv")}
    high={r["scene"]:r for r in table(HERE/"icl_high.csv")}
    assert len(rows)==1296 and len(ledger)==144
    for (s,w,k,a),v in ledger.items():
        native=meta[s]if w=="160"else high[s+"_"+w]
        n=int(v["old"])+int(v["new"])
        expected=148+20*n+(49+9*n if a=="vector"else 0)
        assert int(v["size"])==expected and v["frames"]==native["writes"] and native["valid"]=="1"
        assert int(v["stride"])==int(k)*int(w)//160
        assert int(v["old"])<=int(v["frames"])*(1200 if k=="4"else 2160)
        assert int(v["new"])<=.65*int(v["old"]) and int(v["new"])>0
        assert (int(v["groups"])==0)==(a=="base") and float(v["max_error"])<=.001
        for method in MODES:
            r=rows[s,w,k,a,method]
            assert all(isfinite(float(x))for t,x in r.items() if t not in ("scene","reader","arm"))
            b=external[s,"go"+w,method]
            assert all(r[t]==b[t]for t in ("views","channels","valid","edge","r3_n","r7_n","mesh_valid"))
            assert int(r["valid"])==sum(int(r[x])for x in ("miss","close","distant","ok10"))
            assert abs(float(r["psnr"])-10.*log10(255**2*int(r["channels"])/int(r["sse"])))<1.e-8
            same=rows[s,w,k,a,"expected"]
            assert all(r[t]==same[t]for t in ("sse","ssim","lpips","miss"))
            assert int(r["ok10"])-int(same["ok10"])==int(r["gain"])-int(r["harm"])
            if a=="vector":
                assert all(r[t]==rows[s,w,k,"odds",method][t] for t in r if t not in ("arm","sse","psnr","ssim","lpips"))
    return rows,external,ledger,meta,high


def summary(rows,external,ledger,meta,high):
    for g in ("intact","clean","noise"):
        sites=GROUPS[g]
        for w,m in product(WIDTHS,MODES):
            comp=projection(g,sites,"go",[external[s,"go"+w,m]for s in sites])
            info=[meta[s] if w=="160"else high[s+"_"+w]for s in sites]
            yield dict(width=w,spacing="external",points=mean(int(q["points"])for q in info),
                       bytes=mean(int(q["size"])for q in info),**comp)
            for k,a in product(SPACING,ARMS):
                info=[ledger[s,w,k,a]for s in sites]
                stats=projection(g,sites,a,[rows[s,w,k,a,m]for s in sites])
                yield dict(width=w,spacing=k,points=mean(int(q["old"])+int(q["new"]) for q in info),
                           bytes=mean(int(q["size"])for q in info),**stats)


def contrast(rows,external,ledger,meta,high):
    for w,k,m in product(WIDTHS,SPACING,("expected","band_ray")):
        for a,b in (("vector","go"),("odds","go"),("base","go"),("vector","odds"),("odds","base")):
            def local(s,arm):
                r=external[s,"go"+w,m] if arm=="go"else rows[s,w,k,arm,m]
                return projection("one",[s],arm,[r])
            by=[(local(s,a),local(s,b))for s in PRIMARY]
            for f in METRICS:
                diff=[x[f]-y[f]for x,y in by]
                sign=-1 if f in LOWER else 1
                leave=[mean(q for s,q in zip(PRIMARY,diff,strict=True) if s[0]!=j)for j in "0123"]
                yield dict(width=w,spacing=k,reader=m,model=a,reference=b,metric=f,delta=mean(diff),
                           wins=sum(x*sign>0. for x in diff),losses=sum(x*sign<0. for x in diff),
                           minimum=min(diff),maximum=max(diff),omit_min=min(leave),omit_max=max(leave))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=verify()
    output("grid_summary",summary(*data),args.check)
    output("grid_effect",contrast(*data),args.check)
