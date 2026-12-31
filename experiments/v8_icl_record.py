"""Recheck all 32 input configurations and physical map files before opening synthetic query images."""
from hashlib import sha256
import json
import os
from pathlib import Path
from subprocess import check_output
import sys

import numpy as np

from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_icl_source import HOME,verify,TASKS
from experiments.v8_icl_data import ALL,get,key
from experiments.v8_icl_fields import trajectory
from experiments import v8_icl_go as external,v8_icl_dense as dense,v8_icl_fields as fields
from experiments.v8_store import reopen
from experiments.v8_overview import check,digest
from experiments.v8_public_weights import entries

CODE=Path(__file__).resolve().parents[1]
QUEUES=("icl_source","icl_calibration","icl_data","icl_fields","icl_go","icl_dense")
TABLES=("icl_record","icl_sources","icl_models")


def checked(args):
    name=key(*args)
    poses=trajectory(args)
    t,c,z=get(*args,packet=False)
    record=external.DEST/name/"receipt.json"
    expected=json.loads(record.read_text())
    row,path=external.receipt(name)
    sig=sha256()
    for color,depth in zip(c,z,strict=True):
        sig.update(color.tobytes()+depth.astype("<u2").tobytes())
    assert sig.hexdigest()==expected["sensor"] and np.array_equal(t[1::2],poses["separate"])
    info={"scene":name,"writes":len(t),"pose_file":sha(fields.DEST/name/"trajectory.npz"),
          "sensor_file":sig.hexdigest(),"control":sha(record)}
    result=[]
    for kind,where in (("source",fields),("dense",dense)):
        for tag,body in reopen(where.DEST/name,where.ARMS):
            result.append(dict(**info,family=kind,arm=tag,size=len(body),field=sha256(body).hexdigest()))
    assert row["writes"]==len(t)
    result.append(dict(**info,family="external",arm="go",size=row["size"]if path else 0,
                       field=sha(path) if path else "NA"))
    assert len(result)==76
    return result


def drivers():
    tree=check_output(["git","rev-parse","HEAD"],text=True,cwd=CODE).strip()
    names=["experiments/v8_icl_"+k+".py"for k in
           ("source","calibrate","data","go","fields","dense","record","read")]
    names.extend(["src/splatgain/"+k for k in ("v8_reference_factor.py","v8_joint_write.py","v8_mesh.py",
                  "native/v8_mesh_depth.cpp","v8_birth.py","v8_owned_solve.py","v8_deploy.py")])
    names.extend("experiments/v8_"+n+".py"for n in ("panel","factor","reflow","joint_fit"))
    for rel in names:
        data=sha256(check_output(["git","show",tree+":"+rel],cwd=CODE)).hexdigest()
        assert data==sha(CODE/rel)
        yield dict(revision=tree,file=rel,sha256=data)


def models():
    from experiments.v8_factor import NETS
    all_rows=entries()
    for kind,n in NETS:
        row,=[v for v in all_rows if v["group"]=="joint_pose"and v["kind"]==kind and v["seed"]==str(n)]
        path=ROOT/"joint_pose"/kind/str(n)/"model.pt"
        assert digest(path)==row["source"]
        yield dict(group="joint_pose",kind=kind,seed=n,file=row["file"],digest=row["source"],format="training")
    row,=[v for v in all_rows if v["group"]=="residual_fit"and v["kind"]=="odds"and v["seed"]=="11"]
    assert digest(ROOT/"release"/row["file"])==row["sha256"]
    yield dict(group="residual_fit",kind="odds",seed=11,file=row["file"],digest=row["sha256"],format="inference")


def record():
    for q in QUEUES:
        assert (ROOT/f"receipts/{q}.exit").read_text().strip()=="0"
        info,_=check(ROOT,q,json.loads((ROOT/f"receipts/{q}.json").read_text()),True)
        print(q,info,flush=True)
    for task in TASKS:
        verify(task)
    output=[r for args in ALL for r in checked(args)]
    assert len(output)==2432 and len({(r["scene"],r["family"],r["arm"])for r in output})==2432
    for k,data in zip(TABLES,(output,list(drivers()),list(models())),strict=True):
        save(k,data)


def validate():
    root=ROOT/"receipts"
    f=root/"icl_record_check.json"
    root_rec=json.loads((root/"icl_record.json").read_text())
    assert not root_rec["failed"] and root_rec["done"]["check"]==sha(f)
    job=json.loads(f.read_text())
    for tag in TABLES:
        path="results/"+tag+".csv"
        assert job["outputs"][path]==sha(ROOT/path)
    for v in read(ROOT/"results/icl_sources.csv"):
        assert sha(CODE/v["file"])==v["sha256"]
    return read(ROOT/"results/icl_record.csv")


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["check"]:
        record()
    elif not sys.argv[1:]:
        run("icl_record",{"check":(set(),"v8_icl_record",["check"],["results/"+f+".csv"for f in TABLES])},1)
    else:
        raise ValueError("unexpected argument")
