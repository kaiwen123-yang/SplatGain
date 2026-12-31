"""Inventory the output before any query is decoded. Do not compute a quality score here."""
from itertools import product
from math import isfinite
from experiments.v9_check import HERE,table,index
from experiments.v9_office_input_check import IDS,SENSORS,WIDTHS,verify as check_source

ANCHORS=("base","odds","vector","context","mass","mild")
SETS=tuple(product(IDS,SENSORS,WIDTHS))
TAGS=tuple("_".join(k)for k in SETS)


def verify():
    check_source()
    anchors=index(table(HERE/"office_anchors.csv"),"scene arm",[TAGS,ANCHORS])
    external=index(table(HERE/"office_go.csv"),"scene",[TAGS])
    source=index(table(HERE/"office_writes.csv"),"path sensor width",[IDS,SENSORS,WIDTHS])
    for case,label in zip(SETS,TAGS,strict=True):
        reference=source[case]
        obs=external[label,]
        assert obs["writes"]==reference["count"]
        if obs["valid"]=="1":
            assert obs["keyframes"]==obs["reported"]==obs["writes"]
            assert obs["status"]=="0" and obs["exact"]==obs["clean"]==obs["complete"]=="1"
            assert 0<=max(float(obs["max_m"]),float(obs["max_rad"]))<1.e-6
            assert int(obs["points"])>0 and int(obs["size"])>0
        else:
            assert obs["valid"]=="0"and int(obs["size"])==0
        for a in ANCHORS:
            target=anchors[label,a]
            assert target["writes"]==reference["count"] and target["points"]==anchors[label,"base"]["points"]
            assert int(target["calls"])==2*int(target["groups"])and int(target["groups"])>0
            assert 0<=int(target["extended"])<=int(target["retried"])<=int(target["calls"])
            assert isfinite(float(target["max_error"]))and float(target["max_error"])<=.001
            n=int(target["points"])
            assert int(target["size"])==148+20*n+(49+9*n if a not in ANCHORS[:2]else 0)+(18476 if a in ANCHORS[3:]else 0)
    retained=table(HERE/"office_storage.csv")
    assert len(retained)==8 and sum(int(q["transport_bytes"])for q in retained)==4160170309
    assert sum(int(q["retained"])for q in retained)==1954
    print("prepared",len(anchors),"external deliveries",sum(int(r["valid"])for r in external.values()))
    print("input check only, no evaluation image is required")
    return anchors,external


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
