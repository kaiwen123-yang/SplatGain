"""Fixed-denominator sensitivity. Common image translations do not constitute a pose estimate."""
import argparse
from itertools import product
from statistics import mean
from experiments.v9_check import HERE,index,table,emit,pct
from experiments.v9_witness_check import TUM,LAPS,SEGMENTS,groups

BANDS=("all","near","middle","far")
PXS=("0","1","2","4")
CM=("10","2")
RADII=("3","7")
FIELDS=("centre","one","two","both")


def conditions(s):
    if s in TUM:
        return ("registered","shifted24","common","mocap_rgb","mocap_depth")
    if s in LAPS:
        return ("registered","shifted24","previous","adjacent")
    return ("registered","shifted24")


def verify():
    rows=index(table(HERE/"shifts.csv"),"scene pose radius band px cm")
    old=index(table(HERE/"observed.csv"),"scene source cm radius sample arm reader")
    count=0
    for s in SEGMENTS:
        for pose,r,b,p,c in product(conditions(s),RADII,BANDS,PXS,CM):
            count+=1
            v=rows[s,pose,r,b,p,c]
            assert all(int(t)>=0 for k,t in v.items()if k not in ("scene","pose","band"))
            assert int(v["total"])>=int(v["active"])>=int(v["centre"])>=int(v["one"])>=int(v["two"])>=int(v["both"])
            assert int(v["views"])>=int(v["ready"]) and int(v["cameras"])<=12*int(v["ready"])
            assert v["total"]==rows[s,"registered",r,b,"0","10"]["total"]
            if pose in ("mocap_rgb","mocap_depth"):
                assert all(v[k]==rows[s,"common",r,b,p,c][k]for k in ("total","active","ready","cameras"))
            for t in FIELDS:
                assert int(v[t])<=int(rows[s,pose,r,b,p,"10"][t])
                assert int(v[t])<=int(rows[s,pose,r,b,"4",c][t])
                if p!="0":
                    assert int(v[t])>=int(rows[s,pose,r,b,PXS[PXS.index(p)-1],c][t])
            if b=="all":
                for k in ("total","active",*FIELDS):
                    assert int(v[k])==sum(int(rows[s,pose,r,sub,p,c][k])for sub in BANDS[1:])
                if p=="0"and pose in ("registered","adjacent"):
                    src="write"if pose=="registered"else"adjacent"
                    def at(group):
                        return int(old[s,src,c,r,group,"unchanged","expected"]["centres"])
                    assert int(v["active"])==at("all")-at("absent_pose")
                    assert int(v["centre"])==int(v["active"])-at("no_centre")
                    assert int(v["one"])==at("one_view")+at("repeated")+at("both_sets")
                    assert int(v["two"])==at("repeated")+at("both_sets") and int(v["both"])==at("both_sets")
    assert count==len(rows)==3072
    return rows


def summary(rows):
    for group,sites,source in groups():
        if group in ("adjacent","common"):
            continue
        for pose,r,b,p,c in product(conditions(sites[0]),RADII,BANDS,PXS,CM):
            vr=[rows[s,pose,r,b,p,c]for s in sites]
            combined={t:sum(int(x[t])for x in vr)for t in ("views","ready","cameras","total","active",*FIELDS)}
            fractions={}
            for t in FIELDS:
                rates=[pct(int(x[t]),int(x["total"]))for x in vr if int(x["total"])]
                fractions[t+"_pct"]=pct(combined[t],combined["total"])
                fractions[t+"_mean"]=mean(rates)if rates else ""
            yield dict(group=group,pose=pose,radius=r,band=b,px=p,cm=c,**combined,**fractions)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    opts=p.parse_args()
    emit("shift_summary",summary(verify()),opts.check)
