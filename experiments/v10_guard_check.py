"""Paired read-back of fused foreground actions with and without a source-only veto."""
import argparse
import io
import csv
import json
from itertools import product
from statistics import mean
from unittest.mock import patch

from experiments.v10_audit import ARMS,CASES,HOME,TUM,LAPS,DEV,SEEDS,READERS,rows,validate,values
from experiments.v10_effects import GROUPS,NAMES
from experiments.v10_protocol import verify,run_root,digest
from experiments.v10_queue import checked
from experiments.v10_guard import ARMS as GUARD, NAMES as BANK


def verify_live(root):
    checked(root,"Guard")
    captures=root/"Guard"
    stamps=json.loads((captures/"maps.json").read_text())
    assert set(stamps)==set(DEV)
    from splatgain.v5_wire import decode
    from splatgain.v10_veto import remove,roll_active
    for s,key in product(DEV,BANK):
        if key==BANK[0]:
            assert verify(captures/s,stamps[s])["scene"]==s
        raw=(root/"Maps"/s/(key+".bin")).read_bytes()
        live=decode(raw)[:,10]>0
        trimmed=(captures/s/(key+"_guard.bin")).read_bytes()
        control=(captures/s/(key+"_shuffle.bin")).read_bytes()
        mask=live & (decode(trimmed)[:,10]==0)
        assert remove(raw,mask)==trimmed and remove(raw,roll_active(live,mask))==control
        entry,=[v for v in rows(captures/s/"decisions.csv") if v["arm"]==key]
        assert int(entry["active"])==int(live.sum()) and int(entry["vetoed"])==int(mask.sum())
    for file in ("quality","decisions"):
        assert digest(captures/(file+".csv"))==digest(HOME/("Guard_"+file+".csv"))
    print("verified 105 pairs of physical vetoes and matched deletions")


def datasets():
    with patch.dict(CASES,{"Guard":DEV}), patch.dict(ARMS,{"Guard":("base",*GUARD)}):
        # Both sets of readouts are required for these supplementary maps.
        q=rows(HOME/"Guard_quality.csv")
        for subset in ("held","query"):
            part=[dict(x,subset="query")for x in q if x["subset"]==subset]
            validate("Guard",part)
        a={(v["scene"],v["subset"],v["reader"],v["arm"]):v for v in q}
    assert len(a)==len(q)==900
    b=validate("Read",rows(HOME/"Read_quality.csv"))
    for key,v in a.items():
        if key[3]=="base":
            assert all(y==b[key][k]for k,y in v.items()if k!="task")
    packets=rows(HOME/"Guard_decisions.csv")
    bank={(v["scene"],v["arm"]):v for v in packets}
    assert len(packets)==len(bank)==105
    source={(v["scene"],v["arm"]):v for v in rows(HOME/"Maps_writes.csv")}
    for key in product(DEV,BANK):
        v=bank[key]
        assert v["active"]==source[key]["active"]
        assert 0<=int(v["passes"])<=int(v["vetoed"])<=int(v["active"])
    return a,b,bank


def summary(a,b,bank):
    for view,mode in product(("held","query"),READERS):
        for method in ("joint","plain","analytic"):
            models=[method] if method=="analytic" else [f"{method}_{i}"for i in SEEDS]
            for group,scenes in GROUPS.items():
                cases=list(product(scenes,models))
                active=sum(int(bank[k]["active"])for k in cases)
                deleted=sum(int(bank[k]["vetoed"])for k in cases)
                for control in ("base","full","shuffle"):
                    deltas=[]
                    for s,k in cases:
                        key=s,view,mode
                        x=values(a[(*key,k+"_guard")])
                        if control=="shuffle":
                            ref=a[(*key,k+"_shuffle")]
                        else:
                            ref=b[(*key,"base" if control=="base"else k)]
                        y=values(ref)
                        deltas.append({m:x[m]-y[m]for m in NAMES})
                    yield dict(subset=view,reader=mode,method=method,group=group,control=control,
                               samples=len(cases),active=active,removed=deleted,
                               no_more_near=sum(t["close"]<=0 for t in deltas),
                               thin_and_clear=sum(t["close"]<=0 and t["r3_hit"]>=0 and t["r7_hit"]>0
                                                  and t["miss"]<=0 for t in deltas),
                               **{m:mean(t[m]for t in deltas) for m in NAMES})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--live",action="store_true")
    args=parser.parse_args()
    if args.live:
        verify_live(run_root())
    data=list(summary(*datasets()))
    assert len(data)==144
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    path=HOME/"guard_summary.csv"
    if args.check:
        assert buf.getvalue().encode()==path.read_bytes()
    else:
        path.write_bytes(buf.getvalue().encode())
    for v in data:
        if v["subset"]=="query"and v["reader"]=="expected"and v["method"]=="joint":
            print(v["group"],v["control"],v["active"],v["removed"],v["thin_and_clear"],
                  *[round(v[k],6) for k in ("ok10","ok2","close","miss","r3_hit","r7_hit","lpips")])
