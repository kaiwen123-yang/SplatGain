"""Recompute all exposure classes against the old strict profile denominator."""
import argparse
from itertools import product
from statistics import mean
from experiments.v9_check import HERE,OLD,table,index,emit,pct
from experiments.v8_layers_check import TUM,PRIMARY,LAPS

SEGMENTS=(*TUM,*PRIMARY,*LAPS)
SAMPLES=("absent_pose","no_centre","centre_only","across_views","one_view","repeated","both_sets")
PREDICATES={"all":("all",),"centre":SAMPLES[2:],"three":SAMPLES[3:],"one":SAMPLES[4:],
             "two":SAMPLES[5:],"both":SAMPLES[6:],"neither":SAMPLES[:4]}
METRICS=("centres","centre","flanks","depths","joint")
WIDTHS=("3","7")
READS=("expected","band_ray")


def networks(s):
    if s in LAPS:
        return ("unchanged","mass","dual","polished")
    return ("unchanged","mass")if s=="1_desk2"else("unchanged","mass","go")


def groups():
    yield "clean",tuple(s for s in PRIMARY if "_clean_"in s),"write"
    yield "noise",tuple(s for s in PRIMARY if "_noise_"in s),"write"
    yield "fr1",TUM,"write"
    yield "common",tuple(s for s in TUM if s!="1_desk2"),"write"
    yield "corridor",LAPS,"write"
    yield "adjacent",LAPS,"adjacent"


def verify():
    r=index(table(HERE/"observed.csv"),"scene source cm radius sample arm reader")
    old=index(table(OLD/"support_field_read.csv"),"scene width arm reader")
    real=index(table(OLD/"real_grid_read.csv"),"scene width arm reader")
    synthetic=index(table(OLD/"icl_readers.csv"),"scene model reader")
    seen=0
    for scene in SEGMENTS:
        w="160"if scene in LAPS else"640"
        sources=("write","adjacent")if scene in LAPS else ("write",)
        for src,cm,u,a,m in product(sources,("2","10"),WIDTHS,networks(scene),READS):
            def select(k,tol=cm):
                return r[scene,src,tol,u,k,a,m]
            total=select("all")
            names=[select(state)for state in SAMPLES]
            seen+=8
            for v in (*names,total):
                assert 0<=int(v["joint"])<=int(v["depths"])<=min(int(v["centre"]),int(v["flanks"]))
                assert max(int(v["centre"]),int(v["flanks"]))<=int(v["centres"])
                assert v["centres"]==r[scene,src,cm,u,v["sample"],"unchanged","expected"]["centres"]
                assert v["views"]==total["views"] and v["lost"]==total["lost"]
                assert all(v[t]=="0" for t in METRICS[1:])or v["sample"]!="absent_pose"
            for k in METRICS:
                assert sum(int(v[k])for v in names)==int(total[k])
                assert total[k]==r[scene,"write","10",u,"all",a,m][k]
            if a in ("unchanged","mass"):
                ref=old[scene,w,a,m]
            elif a=="go":
                ref=real[scene,w,"go0",m]if scene in TUM else synthetic[scene,"go640",m]
            else:
                ref=None
            if ref is not None:
                assert ref["views"]==total["views"]
                assert ref["r"+u+"_n"]==total["centres"] and ref["r"+u+"_hit"]==total["joint"]
            for flags in PREDICATES.values():
                if flags==PREDICATES["neither"]:
                    continue
                for f in METRICS:
                    assert sum(int(select(t,"2")[f])for t in flags)<=sum(int(select(t,"10")[f])for t in flags)
    assert len(r)==seen==3776
    return r


def summary(r):
    for label,sites,src in groups():
        for cm,radius,a,m in product(("2","10"),WIDTHS,networks(sites[0]),READS):
            if any(a not in networks(s)for s in sites):
                continue
            base=[int(r[s,src,cm,radius,"all",a,m]["centres"])for s in sites]
            for state,items in PREDICATES.items():
                q=[[r[s,src,cm,radius,t,a,m]for t in items]for s in sites]
                counts=[{k:sum(int(x[k])for x in v)for k in METRICS}for v in q]
                total={k:sum(u[k]for u in counts)for k in METRICS}
                n=total["centres"]
                f=[pct(u["joint"],u["centres"])for u in counts if u["centres"]]
                yield dict(group=label,cm=cm,radius=radius,arm=a,reader=m,support=state,
                        scenes=len(sites),present=len(f),all_centres=sum(base),**total,
                        share=pct(n,sum(base)),rate=pct(total["joint"],n),
                        mean_share=mean(pct(u["centres"],v)for u,v in zip(counts,base,strict=True)),
                        mean_rate=mean(f)if f else "")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    emit("observed_summary",summary(verify()),args.check)
