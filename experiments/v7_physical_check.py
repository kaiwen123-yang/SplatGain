"""Compare linear and realized utility contributions on internal writer rays."""
import argparse
from pathlib import Path
import os
import math
import json
from experiments.v7_results import PUBLIC,read,verify_group
from experiments.v7_protocol import PLACE,HELD
from experiments.v7_counter_grid import ACTORS

STAGE="physical_teacher"
ROLES=("camera","old","birth")
VERSIONS=("real","motion","mixed")


def check(d,root=None):
    records=read(d/f"{STAGE}.csv")
    weights=read(d/"countervalue_11_models.csv")
    assert [t["kind"]for t in weights]==list(ACTORS)
    model=weights[0]["weights"]
    order=tuple(dict.fromkeys(r["scene"]for r in records))
    assert len(order)==24 and not set(order)&set(HELD)
    fit={r["scene"]for r in records if r["split"]=="fit"}
    assert len(fit)==20 and set(order)==fit|set(PLACE)
    assert len(records)==216 and len({t["target"]for t in records})==72
    if root:
        import torch
        from experiments.v7_physical_teacher import target,ROOTS
        from splatgain.v7_countervalue import allocation
        verify_group(root,STAGE,24)
        assert order==tuple(ROOTS)
        assert records==[t for s in order for t in read(d/f"{STAGE}_{s}.csv")]
    for s in order:
        if root:
            values=json.loads((root/STAGE/s/"sealed.json").read_text())
            assert [r for r in records if r["scene"]==s]==[{a:str(v)for a,v in row.items()}for row in values]
        for v in VERSIONS:
            group=[q for q in records if q["scene"]==s and q["variant"]==v]
            assert [q["role"]for q in group]==list(ROLES)
            for k in ("model","target","valid","new_before","new_after"):
                assert len({q[k]for q in group})==1
            for q in group:
                assert q["model"]==model and q["split"]==("internal"if s in PLACE else "fit")
                n=int(q["valid"])
                assert 0<n<=110592
                for sign in ("pos","neg"):
                    assert 0<=int(q["hit_"+sign])<=min(int(q["actual_"+sign]),int(q["linear_"+sign]))<=n
                assert int(q["opposite"])+int(q["hit_pos"])+int(q["hit_neg"])<=n
                assert all(math.isfinite(float(q[k]))for k in ("mean_abs_error","mean_zero_error"))
            if root:
                data=target(s,v)
                for label,w in (("exact",8),("linear",8),("change",16)):
                    a=data[label]
                    assert a.shape==(18,96,64,w)and a.isfinite().all()
                    if label!="change":
                        assert (a[...,0]==0).all()and a.abs().max()<=1.
                        torch.testing.assert_close(allocation(a.float()).sum(-1),a[...,7].float(),atol=.00001,rtol=.00001)
    for split in ("fit","internal"):
        for v in VERSIONS:
            for role in ROLES:
                rows=[q for q in records if q["role"]==role and q["variant"]==v and q["split"]==split]
                def sm(k):
                    return sum(int(t[k])for t in rows)
                def avg(k):
                    return round(sum(int(t["valid"])*float(t[k])for t in rows)/sm("valid"),6)
                print(split,v,role,*[sm(k)for k in ("valid","actual_pos","actual_neg","linear_pos","linear_neg",
                    "hit_pos","hit_neg","opposite")],avg("mean_abs_error"),avg("mean_zero_error"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    opt=p.parse_args()
    root=Path(os.environ["SG_RUN"])if opt.live else None
    check(root/"results"if root else PUBLIC,root)
