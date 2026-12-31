"""Replay the frozen analysis, checking the two threshold predicates separately.

The committed input and scoring scripts stay byte-for-byte immutable. Secondary
transition counts are crosschecked from a separate rendering. No totals are changed.
"""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import subprocess

from experiments.v9_office_check import (
    HERE,table,index,emit,signed,SETS,TAGS,VIEWS,METHODS,ANCHORS,FULL,READS,NAMES,GROUPS,
    check_scores,verify_score,decisions,outcomes,differences,additions,comparisons,
)

DISCLOSURE="68279891d063c851937646a702d6396740dad88e"
FREEZE="38d9ecaf4cbdb8350e1ea572763fa5e75708ee0f"
KEY=("3","noise","160","go","band_ray")


def check_frozen():
    root=HERE.parents[1]
    for name,ref in [(k,FREEZE)for k in ("seal","models","methods","cameras")]+[
                     (k,DISCLOSURE)for k in ("read","effect")]:
        file=f"results/v9/office_{name}.csv"
        original=subprocess.check_output(["git","show",ref+":"+file],cwd=root)
        assert original==(root/file).read_bytes()
    for item in table(HERE/"office_methods.csv"):
        if item["category"]=="source":
            data=subprocess.check_output(["git","show",item["commit"]+":"+item["name"]],cwd=root)
            assert sha256(data).hexdigest()==item["sha256"]


def boundary(data):
    audit,=table(HERE/"office_boundary.csv")
    values=table(HERE/"office_rounding.csv")
    assert (audit["path"],audit["sensor"],audit["width"])==KEY[:3]
    observed=data[KEY]
    reference=data[*KEY[:3],"base",KEY[4]]
    for k in ("views","valid","close"):
        assert audit[k]==observed[k]
    assert audit["base_close"]==reference["close"]and audit["base_ok"]==reference["ok10"]and audit["ok"]==observed["ok10"]
    assert audit["alternate_add"]==observed["added_near"]and audit["alternate_remove"]==observed["removed_near"]
    assert int(audit["close"])-int(audit["base_close"])==int(audit["direct_add"])-int(audit["direct_remove"])
    assert int(audit["alt"])-int(audit["base_alt"])==int(audit["alternate_add"])-int(audit["alternate_remove"])
    assert len(values)==len(index(values,"view row col"))>0
    total=[0,0,0,0,0,0]
    for v in values:
        assert 0<=int(v["view"])<int(audit["views"])and 0<=int(v["row"])<480 and 0<=int(v["col"])<640
        z,base,go,diff,limit=(float.fromhex(v[k+"_hex"])for k in ("truth","base","go","diff","limit"))
        assert .30<=z<=8. and go-z==diff and z-.10==limit
        def compare(x):
            return x>0. and x-z<-.10,x>0. and x<limit
        b,o=compare(base)
        q,p=compare(go)
        assert q!=p or b!=o
        assert all(abs((x-z)+.10)<=2*math.ulp(z)for x in (base,go)if len(set(compare(x)))!=1)
        deltas=(int(b)-int(o),int(q)-int(p),int(q and not b)-int(p and not o),
                int(b and not q)-int(o and not p),int(b!=o),int(q!=p))
        total=[a+b for a,b in zip(total,deltas,strict=True)]
    for i,(x,y)in enumerate((("base_close","base_alt"),("close","alt"),("direct_add","alternate_add"),
                              ("direct_remove","alternate_remove"))):
        assert int(audit[x])-int(audit[y])==total[i]
    assert total[4:]==[int(audit["base_disagree"]),int(audit["go_disagree"])]
    assert total[2]-total[3]==1
    print("rendered threshold discrepancies",len(values),"net",total[2]-total[3])
    return audit


def verify():
    check_frozen()
    cameras,external,extra=signed()
    data=index(table(HERE/"office_read.csv"),"path sensor width arm reader")
    tally=boundary(data)
    seen=0
    for case,s in zip(SETS,TAGS,strict=True):
        for a in METHODS:
            if a=="go"and external[s,]["valid"]!="1":
                assert not any((*case,a,m)in data for m in VIEWS)
                continue
            for m in VIEWS:
                key=(*case,a,m)
                v=data[key]
                expected=data[*case,a,"expected"]
                base=data[*case,"base",m]
                if key==KEY:
                    # Only the temporary accounting test uses transitions recomputed
                    # with the exact comparator of the frozen accuracy statistic.
                    view=dict(v,added_near=tally["direct_add"],removed_near=tally["direct_remove"])
                    check_scores(view,expected,base)
                else:
                    check_scores(v,expected,base)
                ref=data[case[0],"clean","640","base","expected"]
                assert all(v[k]==ref[k]for k in ("valid","r3_n","r7_n","edge","long_n"))
                assert v["views"]==cameras[s,]["queries"]
                if a in ("context","vector"):
                    assert all(v[k]==data[*case,"odds",m][k]for k in v if k not in
                               ("arm","sse","valid_sse","psnr","known_psnr","ssim","lpips"))
                seen+=1
    assert len(data)==seen==224
    scores=index(table(HERE/"office_effect.csv"),"path sensor width arm reader")
    result={}
    for s in FULL:
        case=tuple(s.split("_"))
        base=data[*case,"mass","band_ray"]
        for a in NAMES:
            for m in READS:
                r=scores[*case,a,m]
                verify_score(r,base)
                if a=="empty":
                    assert all(r[k]==base[k]for k in ("ok10","ok2","close","miss","r3_hit","r7_hit","sse","valid_sse"))
                result[s,a,m]=r
    assert len(result)==len(scores)==624
    print("unchanged primary rows",seen,"supplementary",len(result))
    return data,extra,result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    data,inputs,scores=verify()
    # The tables still use the raw, unchanged in-memory dictionaries.
    emit("office_summary",outcomes(data),a.check)
    emit("office_change",differences(data),a.check)
    emit("office_decisions",decisions(data),a.check)
    emit("office_layers",additions(inputs,scores,GROUPS),a.check)
    emit("office_layer_effect",comparisons(scores,GROUPS),a.check)
