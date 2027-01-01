"""Verify the main four stages, supplementary experiments and fitted endpoints."""
import argparse
import json
from itertools import product
from statistics import mean

from experiments import v10_audit as audit
from experiments.v10_audit import HOME,rows,validate,live
from experiments.v10_protocol import TUM, KINDS, SEEDS, run_root, digest
from experiments.v10_queue import checked


def training():
    weights=rows(HOME/"weights.csv")
    assert len(weights)==len({v["sha256"]for v in weights})==12
    metadata={(r["kind"],int(r["seed"])):r for r in weights}
    assert set(metadata)==set(product(KINDS,SEEDS))
    values={k:[] for k in KINDS}
    for n in SEEDS:
        history=rows(HOME/f"E{n}_history.csv")
        assert len(history)==40 and len({r["start_sum"]for r in history})==1
        for k in KINDS:
            entry=metadata[k,n]
            assert entry["file"]==f"SplatGain-v10-{k}-{n}.npz" and entry["arrays"]=="92"
            assert entry["step"]=="600" and entry["params"]=="42989678"
            series=[r for r in history if r["kind"]==k]
            assert len(series)==10
            for epoch,v in enumerate(series,1):
                assert int(v["seed"])==n and int(v["step"])==60*epoch and int(v["epoch"])==epoch
                assert v["params"]==entry["params"] and 0<float(v["grad"])<float("inf")
            values[k].append(float(series[-1]["check"]))
    print("12 model histories", {k:round(mean(v),6) for k,v in values.items()})


def camera():
    src=validate("A",rows(HOME/"A_quality.csv"))
    data=rows(HOME/"Pose_cross.csv")
    trials=(("held","tracker"),("held","rgb"),("held","depth"),("query","rgb"),("query","depth"))
    fields=("base","order","signed","opposite")
    by={(r["scene"],(r["subset"],r["pose"]),r["reader"],r["arm"]):r for r in data}
    assert len(by)==len(data)==160
    for s,t,m,arm in product(TUM,trials,audit.READERS,fields):
        v=by[s,t,m,arm]
        ref=src[s,t[0],m,arm]
        assert all(v[k]==ref[k]for k in ("views","valid","edge","r3_n","r7_n"))
        if t in (("held","tracker"),("query","rgb")):
            assert all(v[k]==ref[k] for k in v.keys()-{"pose"})
        assert int(v["hits"])==int(v["ok2"])+int(v["near2"])+int(v["far2"])
        assert int(v["hits"])+int(v["miss"])==int(v["valid"])
    for t in trials:
        def effect(s,a):
            r=by[s,t,"expected",a]
            return 100*int(r["ok2"])/int(r["valid"])
        print(*t,*(round(mean(effect(s,a)-effect(s,"base")for s in TUM),5)for a in fields[1:]))


def intervention():
    table=rows(HOME/"CD_quality.csv")
    modes="old new dual pooled swap reject".split()
    keys=["base","trim","repeat",*modes,"dual_rgb","pooled_rgb"]
    from unittest.mock import patch
    with patch.dict(audit.ARMS,{"CD":keys}),patch.dict(audit.CASES,{"CD":TUM}):
        result=validate("CD",table)
    a=validate("C",rows(HOME/"C_quality.csv"))
    b=validate("D",rows(HOME/"D_quality.csv"))
    counts=rows(HOME/"CD_allocation.csv")
    alloc={(r["scene"],r["arm"]):r for r in counts}
    assert len(counts)==len(alloc)==24
    for s in TUM:
        for k in modes:
            r=alloc[s,k]
            assert 0<=int(r["old"])+int(r["new"])==int(r["chosen"])<=int(r["eligible"])
        assert all(alloc[s,"swap"][x]==alloc[s,"dual"][x]for x in ("chosen","old","new"))
        for m in audit.READERS:
            for arm,ref in (("base",a),("trim",a),("repeat",b)):
                x=(s,"query",m,arm)
                assert all(result[x][k]==ref[x][k]for k in (*audit.CLOCK,*audit.EXTRA))
            for arm in ("dual","pooled"):
                x=(s,"query",m,arm)
                assert all(result[x][k]==result[s,"query",m,arm+"_rgb"][k]for k in
                           (*audit.CLOCK,*audit.EXTRA)if k!="sse")
    print("pose and optical controls verified")


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--full",action="store_true")
    opt=p.parse_args()
    if opt.live:
        root=run_root()
        live(root,opt.full)
        for stage in ("CD","Pose"):
            info=checked(root,stage)
            for f in (root/stage).glob("*.csv"):
                path=HOME/(stage+"_"+f.name)
                if path.exists():
                    assert digest(path)==digest(f)
            print(stage,"verified",info["commit"][:8])
    else:
        training()
        camera()
        intervention()
        audit.inspect(opt.full)


if __name__=="__main__":
    main()
