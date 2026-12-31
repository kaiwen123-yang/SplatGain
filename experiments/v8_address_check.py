"""Measure selected optical mass and paired accuracy with and without a changing shared grid."""
from itertools import product
from math import isfinite
from statistics import mean
import argparse
from experiments.v8_check import HERE,index,table
from experiments.v8_contrast_check import units,SEEDS
from experiments.v8_joint_check import output

METHODS=("signed","plain","nobias")
LABELS=tuple(k+"_"+n for k,n in product(METHODS,SEEDS))
GRIDS=("","fixed_","grid_")
NAMES=("separate",*(g+k for g,k in product(GRIDS,LABELS)))
MASKS=("selected","visible_change","message_change")
SLICES=(("","valid"),("_bad","failed"),("_edge","edge"),("_r3","r3_n"),("_r7","r7_n"))


def verify():
    raw=index(table(HERE/"contrast_score.csv"),"scene arm")
    scenes=tuple(s for s,k in raw if k=="separate")
    assert len(scenes)==25
    writes=index(table(HERE/"address_write.csv"),"scene arm layer",[scenes,LABELS,("old","new")])
    rows=index(table(HERE/"address_read.csv"),"scene arm",[scenes,NAMES])
    parts=index(table(HERE/"address_coverage.csv"),"scene",[scenes])
    for (s,arm,k),v in writes.items():
        assert 0<int(v["selected"])<=int(v["points"])
        assert 0<=int(v["shifted"])<=int(v["drifted"])<=int(v["points"])-int(v["selected"])
        assert 0<=int(v["clipped"])<=int(v["selected"])
        assert v["extent"]in ("0","1") and 0.<=float(v["max_mm"])<=float(v["drift_mm"])+1.e-7
        assert all(v[q]==writes[s,"signed_11",k][q]for q in ("points","selected"))
    for (s,k),x in rows.items():
        anchor=rows[s,"separate"]
        assert all(x[c]==anchor[c]for c in ("views","valid","edge","r3_n","r7_n"))
        assert int(x["ok10"])-int(anchor["ok10"])==int(x["gain"])-int(x["harm"])
        assert int(x["valid"])==sum(int(x[t])for t in ("ok10","close","distant","miss"))
        if (s,k)in raw:
            assert all(x[t]==raw[s,k][t]for t in ("ok10","ok2","hits","r3_hit","r7_hit","sse","miss","close"))
    for (s,),r in parts.items():
        ref=rows[s,"separate"]
        assert all(r[k]==ref[k]for k in ("views","valid","edge","r3_n","r7_n"))
        assert int(r["failed"])==int(ref["valid"])-int(ref["ok10"])
        for ext,n in SLICES:
            assert 0<=int(r["selected"+ext])<=int(r[n])
            for k in MASKS[1:]:
                assert 0<=int(r[k+ext])<=int(r["selected"+ext])
    return scenes,writes,rows,parts


def coverage(scenes,writes,rows,parts):
    for group,items in units(scenes).items():
        for m in MASKS:
            line=dict(group=group,subset=m,scenes=len(items))
            for suffix,n in SLICES:
                values=[100.*int(parts[s,][m+suffix])/int(parts[s,][n])for s in items if int(parts[s,][n])]
                line[n]=mean(values)if values else ""
                line[n+"_n"]=len(values)
            yield line


def summary(scenes,writes,rows,parts):
    for g,items in units(scenes).items():
        for k,version in product(METHODS,GRIDS):
            label=version+k+"_"
            def value(s,n,metric):
                r=rows[s,label+n]
                return 100.*int(r[metric])/int(r["valid"])
            def base(s,metric):
                r=rows[s,"separate"]
                return 100.*int(r[metric])/int(r["valid"])
            result=dict(group=g,method=k,grid=version.strip("_")or"original",scenes=len(items))
            for metric in ("ok10","ok2","close","miss"):
                d=[mean(value(s,n,metric)for n in SEEDS)-base(s,metric)for s in items]
                assert all(isfinite(x)for x in d)
                result[metric]=mean(d)
                result[metric+"_low"]=min(d)
                result[metric+"_high"]=max(d)
            for t in ("gain","harm","r3_hit","r7_hit"):
                result[t]=sum(int(rows[s,label+n][t])for s,n in product(items,SEEDS))
            yield result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    values=verify()
    output("address_summary",summary(*values),a.check)
    output("address_contact",coverage(*values),a.check)
