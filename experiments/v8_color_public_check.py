"""Offline checks for the public NPZ directional replays and the six-scene kernel audit."""
from itertools import product
from math import isfinite
from experiments.v8_check import HERE,index,table,ROOT
from experiments.v8_ray_check import check
from experiments.v8_cost_check import TUM


def verify():
    arms=("flat","luma","vector")
    codes=("0","1","3")
    public=index(table(HERE/"color_public.csv"),"arm",[arms])
    all_arms=("compact","separate",*arms)
    result=index(table(HERE/"color_public_score.csv"),"scene arm",[("1_desk",),all_arms])
    old,=[r for r in table(ROOT/"v6/direct_pair.csv")if r["scene"]=="1_desk"and r["arm"]=="compact"]
    check(result,"1_desk",all_arms,old)
    for d,a in zip(codes,arms,strict=True):
        v=public[a,]
        assert v["channels"]==d and int(v["writes"])==72 and int(v["points"])==89420
        assert int(v["size"])==197+(20+3*int(d))*int(v["points"])
        assert int(v["common"])==306931 and int(v["rgb_changes"])==int(v["max_code"])==0
        q=result["1_desk",a]
        assert int(q["valid"])==3208480 and int(q["ok10"])==2762563 and int(q["views"])==14
        assert len(v["field"])==64
    groups=(*TUM,"2_flowerbouquet","lap3")
    records=index(table(HERE/"direction_check.csv"),"scene batch channels",[groups,("1","2","4"),codes])
    for (s,b,d),r in records.items():
        assert all(isfinite(float(x))for k,x in r.items() if k!="scene")
        assert 0<=int(r["positive"])<=int(r["points"])
        assert 0<=int(r["changed"])<=int(r["points"])
        assert float(r["measured"])<0 and float(r["upper"])<0
    assert sum(int(r["changed"])for r in records.values())==1718
    print("verified",len(records),"kernel settings and",len(public),"standalone renders")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
