"""Verify the recorded ICL experiment against the pinned code, model inventory and synthetic schedules."""
from hashlib import sha256
from itertools import product
import re
import subprocess

from experiments.v8_check import HERE,index,table
from experiments.v8_icl_input_check import verify as inputs,CASES,LABELS
from experiments.v8_factor_check import KINDS,SEEDS,LABELS as METHODS

SOURCE=("separate",*METHODS,"camera_only","edit_old","edit_new")
DENSE=("separate","direct","direct_checked","geometry","photometric","wrong","muted","nobias","prior",
       "checked_joint_11","checked_unpaired_11",*(f"full_{k}_{n}" for n,k in product(SEEDS,KINDS)),
       "base__separate","base__direct","base__full_joint_11","base__full_unpaired_11")
PROGRAM="37784ea1bfd309408ebb6db55bbf23bf3d86902a"


def verify():
    data=inputs()
    code=table(HERE/"icl_sources.csv")
    assert len(code)==len({r["file"]for r in code})==19
    for r in code:
        assert r["revision"]==PROGRAM
        assert re.fullmatch(r"(experiments|src/splatgain)(/native)?/v8_[a-z_]+[.](py|cpp)",r["file"])
        content=subprocess.check_output(["git","show",PROGRAM+":"+r["file"]],cwd=HERE.parents[1])
        assert sha256(content).hexdigest()==r["sha256"]
    models=index(table(HERE/"public_weights.csv"),"group kind seed")
    rows=index(table(HERE/"icl_models.csv"),"group kind seed")
    assert set(rows)=={("joint_pose",k,n)for k,n in product(KINDS,SEEDS)}|{("residual_fit","odds","11")}
    for k,r in rows.items():
        assert models[k]["file"]==r["file"]
        assert r["digest"]==models[k]["source" if k[0]=="joint_pose"else"sha256"]
    actual=index(table(HERE/"icl_record.csv"),"scene family arm")
    source=index(table(HERE/"icl_fields.csv"),"scene arm",[LABELS,SOURCE])
    dense=index(table(HERE/"icl_dense.csv"),"scene arm",[LABELS,DENSE])
    external=index(table(HERE/"icl_go.csv"),"scene",[LABELS])
    assert len(actual)==2432 and len(source)==1440 and len(dense)==960
    for case,label in zip(CASES,LABELS,strict=True):
        t=data[case]
        f=external[label,]
        assert f["writes"]==t["writes"]==f["reported"]==f["keyframes"]
        assert f["status"]=="0" and f["clean"]==f["exact"]==f["complete"]==f["valid"]=="1"
        assert max(float(f[k])for k in ("max_m","max_rad"))<1.e-6
        original=actual[label,"source","separate"]
        for family,arms,ledger in (("source",SOURCE,source),("dense",DENSE,dense),("external",("go",),None)):
            for a in arms:
                r=actual[label,family,a]
                assert all(re.fullmatch("[a-f0-9]{64}",r[k]) for k in ("pose_file","sensor_file","control","field"))
                assert all(r[k]==original[k]for k in ("sensor_file","pose_file","control"))
                assert r["writes"]==t["writes"]
                w=ledger[label,a] if ledger is not None else f
                assert r["size"]==w["size"] and int(r["size"])>0
                if family=="source":
                    assert int(w["points"])==int(t["old"])+int(t["new"])
                    assert int(w["size"])==148+20*int(w["points"])
                    assert w["cameras"]==t["cameras"] and 0<=float(w["source_max_m"])<.0001
                if family=="dense":
                    assert int(w["size"])==148+20*(int(w["old"])+int(w["new"]))
                    assert w["writes"]==t["writes"] and (int(w["groups"])==0)==a.startswith("base__")
        j,mode,gap,_=case
        assert original["sensor_file"]==actual["_".join((j,mode,gap,"natural")),"source","separate"]["sensor_file"]
    assert len({r["sensor_file"] for r in actual.values()})==16
    print("verified",len(actual),"registered reconstructions,",len(rows),"models,",len(code),"programs")
    return actual


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    verify()
