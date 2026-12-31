"""Verify the one new synthetic room with no installed renderer. Emit all outcomes including ties."""
import argparse
from itertools import product
from math import isfinite
import re
from statistics import mean

from experiments.v9_check import HERE,table,index,emit
from experiments.v9_office_build_check import IDS,WIDTHS,SENSORS,ANCHORS,SETS,TAGS,verify as initial
from experiments.v9_measure_check import check_scores,output,value,diff,LOWER,METRICS
from experiments.v9_partition_maps_check import (NAMES,READS,verify_writes,verify_score,
                                                report as additions,effects as comparisons)

FULL=tuple(k for k in TAGS if k.endswith("_640"))
VIEWS=("expected","band_ray")
METHODS=(*ANCHORS,"go")
GROUPS=[(m,tuple(k for k in FULL if "_"+m+"_"in k))for m in SENSORS]
TESTS=("ok10","ok2","close","miss","r3","r7","psnr","ssim","lpips")


def signed():
    prior,external=initial()
    model=index(table(HERE/"office_models.csv"),"method seed")
    binary=index(table(HERE/"office_methods.csv"),"category name")
    files=index(table(HERE/"office_seal.csv"),"scene family arm")
    cameras=index(table(HERE/"office_cameras.csv"),"scene",[TAGS])
    extra=index(table(HERE/"office_extra.csv"),"scene arm",[FULL,NAMES])
    verify_writes(extra)
    assert len(model)==13 and len({v["commit"]for v in binary.values()})==1
    assert all(re.fullmatch("[0-9a-f]{64}",v["sha256"]) for v in binary.values())
    assert all(("source",f"experiments/v9_office_{p}.py")in binary for p in ("check","score","seal"))
    learned=table(HERE/"partition_weights.csv")+table(HERE.parent/"v8/protected_inference.csv")
    assert {v["file"]:v["weights"]for v in model.values()}=={v["file"]:v["sha256"]for v in learned}
    assert len(files)==424 and len(extra)==312
    streams=index(table(HERE/"office_writes.csv"),"path sensor width")
    for case,s in zip(SETS,TAGS,strict=True):
        v=cameras[s,]
        assert v["writes"]==streams[case]["count"]and v["stream"]==streams[case]["stream"]
        assert int(v["queries"])==(38,25,22,31)[int(case[0])]
        shared=cameras[case[0]+"_clean_640",]
        assert all(v[k]==shared[k]for k in ("query_manifest","query_pose","input_pose"))
        for a in ANCHORS:
            assert files[s,"anchor",a]["size"]==prior[s,a]["size"]
        assert files[s,"external","go"]["size"]==external[s,]["size"]
        if s in FULL:
            for a in NAMES:
                assert files[s,"supplement",a]["size"]==extra[s,a]["size"]
                assert extra[s,a]["base_bytes"]==prior[s,"mass"]["size"]
    for (s,f,a),v in files.items():
        assert re.fullmatch("[a-f0-9]{64}",v["field"])or(f=="external"and v["field"]=="NA"and v["size"]=="0")
    print("sealed",len(files),"artifacts",len(model),"models",len(binary),"source and binary identities")
    return cameras,external,extra


def verify():
    cameras,external,extra=signed()
    data=index(table(HERE/"office_read.csv"),"path sensor width arm reader")
    n=0
    for case,s in zip(SETS,TAGS,strict=True):
        for a,m in product(METHODS,VIEWS):
            key=(*case,a,m)
            if a=="go"and external[s,]["valid"]!="1":
                assert key not in data
                continue
            q=data[key]
            check_scores(q,data[*case,a,"expected"],data[*case,"base",m])
            ref=data[case[0],"clean","640","base","expected"]
            assert q["views"]==cameras[s,]["queries"]
            assert all(q[k]==ref[k]for k in ("valid","r3_n","r7_n","edge","long_n"))
            if a in ("context","vector"):
                assert all(q[k]==data[*case,"odds",m][k]for k in q if k not in (
                       "arm","sse","valid_sse","psnr","known_psnr","ssim","lpips"))
            n+=1
    assert n==len(data)
    scores=index(table(HERE/"office_effect.csv"),"path sensor width arm reader")
    result={}
    for s in FULL:
        case=tuple(s.split("_"))
        base=data[*case,"mass","band_ray"]
        for a,m in product(NAMES,READS):
            r=scores[*case,a,m]
            verify_score(r,base)
            if a=="empty":
                assert all(r[k]==base[k]for k in ("ok10","ok2","close","miss","r3_hit","r7_hit","sse","valid_sse"))
            result[s,a,m]=r
    assert len(result)==len(scores)==624
    print("main readouts",len(data),"supplementary readouts",len(scores))
    return data,extra,result


def outcomes(data):
    for w,m,mode in product(WIDTHS,VIEWS,SENSORS):
        for a in METHODS:
            rows=[data[j,mode,w,a,m]for j in IDS if (j,mode,w,a,m)in data]
            if rows:
                yield dict(width=w,sensor=mode,arm=a,reader=m,**output(rows))


def differences(data):
    for w,m,mode in product(WIDTHS,VIEWS,SENSORS):
        for a,b in ((a,b)for b in ("go","vector","context")for a in ANCHORS if a!=b):
            ids=[j for j in IDS if (j,mode,w,a,m)in data and (j,mode,w,b,m)in data]
            pairs=[(data[j,mode,w,a,m],data[j,mode,w,b,m])for j in ids]
            for metric in METRICS:
                yield dict(width=w,sensor=mode,arm=a,reference=b,reader=m,**diff(pairs,ids,metric))


def decisions(data):
    for j,s,w in SETS:
        for m in VIEWS:
            a=data[j,s,w,"mass",m]
            b=data.get((j,s,w,"go",m))
            tests={}
            for k in TESTS:
                result=""
                if b is not None:
                    x,y=value(a,k),value(b,k)
                    if x is not None and y is not None:
                        result=int(x<y if k in LOWER else x>y)if k in ("ok10","ok2")else int(x<=y if k in LOWER else x>=y)
                tests[k]=result
            yield dict(path=j,sensor=s,width=w,reader=m,paired=int(b is not None),all_pass=int(all(tests.values())),**tests)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--sealed",action="store_true")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    if a.sealed:
        signed()
    else:
        data,written,scored=verify()
        emit("office_summary",outcomes(data),a.check)
        emit("office_change",differences(data),a.check)
        emit("office_decisions",decisions(data),a.check)
        emit("office_layers",additions(written,scored,GROUPS),a.check)
        emit("office_layer_effect",comparisons(scored,GROUPS),a.check)
