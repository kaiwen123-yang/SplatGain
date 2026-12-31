"""Attribute every new false near pixel using a partition of the contributor peaks."""
import argparse
from itertools import product
from statistics import mean
from experiments.v9_check import HERE,index,table,emit,pct
from experiments.v9_witness_check import SEGMENTS,groups
from experiments.v8_real_grid_check import metric

KINDS=("base","union","supported","peak","first","narrow","tight","repeat")
STRATA=("weak","single","apart","repeat")
TOTAL=("gain","harm","new_near")


def verify():
    prior=index(table(HERE/"strip_read.csv"),"scene arm reader")
    obs=index(table(HERE/"peak_read.csv"),"scene arm",[SEGMENTS,KINDS])
    where=index(table(HERE/"peak_part.csv"),"scene stratum",[SEGMENTS,STRATA])
    for (s,a),v in obs.items():
        base=prior[s,"base","band_ray"]
        assert all(v[k]==base[k]for k in ("views","valid","edge","r3_n","r7_n"))
        assert int(v["ok10"])-int(base["ok10"])==int(v["gain"])-int(v["harm"])
        assert int(v["close"])-int(base["close"])==int(v["new_near"])-int(v["repaired_near"])
        assert int(v["valid"])==sum(int(v[k])for k in ("ok10","close","distant","miss"))
        assert int(v["gain"])+int(v["harm"])<=int(v["touched"])<=int(v["valid"])
        if a in ("base","union"):
            old=prior[s,"base" if a=="base"else"shared_front","band_ray"]
            assert all(old[k]==v[k]for k in v if k in old and k not in ("arm",))
        if a=="union":
            for k in TOTAL:
                assert int(v[k])==sum(int(where[s,j][k])for j in STRATA)
                assert int(obs[s,"supported"][k])==int(v[k])-int(where[s,"weak"][k])
    for (s,g),v in where.items():
        assert int(v["terms"])>=int(v["selected"])*(1 if g=="single"else 2)
        assert int(v["gain"])<=int(v["hits"])<=int(v["selected"])-int(v["harm"])
    print("matched",len(obs),len(where))
    return obs,where


def summary(obs):
    for group,scenes,source in groups():
        if source!="write":
            continue
        for a in KINDS:
            r=[obs[s,a]for s in scenes]
            yield dict(group=group,arm=a,conditions=len(r),
                       **{k:mean(metric(v,k)for v in r)for k in ("ok10","ok2","miss","close","distant","edge10","r3","r7")},
                       **{k:sum(int(v[k])for v in r)for k in (*TOTAL,"touched","repaired_near","r3_hit","r7_hit")},
                       wins=sum(int(v["gain"])>int(v["harm"])for v in r),
                       r3_wins=sum(int(v["r3_hit"])>int(obs[v["scene"],"base"]["r3_hit"])for v in r))


def overlaps(entries):
    for group,scenes,source in groups():
        if source!="write":
            continue
        total=sum(int(entries[s,k]["new_near"])for s,k in product(scenes,STRATA))
        for k in STRATA:
            r=[entries[s,k]for s in scenes]
            sums={name:sum(int(v[name])for v in r)for name in (*TOTAL,"terms","selected","hits")}
            n=sums["selected"]
            yield dict(group=group,stratum=k,**sums,near_pct=pct(sums["new_near"],total),
                       mean_terms=sums["terms"]/n if n else "",correct_pct=pct(sums["hits"],n))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opt=p.parse_args()
    data,loc=verify()
    emit("peak_summary",summary(data),opt.check)
    emit("peak_overlap",overlaps(loc),opt.check)
