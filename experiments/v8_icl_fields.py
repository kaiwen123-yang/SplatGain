"""Commit physical motion and surface decisions under paired RGB-D interventions before evaluation."""
import json
import os
import sys
import torch
import numpy as np

from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_controls import save
from experiments.v4_sources import read
from experiments.v8_store import init,pack,store
from experiments.v8_factor import execute,evidence,propagate,LABELS,NETS,load,require,validate_motion
from experiments.v8_icl_data import ALL,CONDITIONS,MOTION,key,get,HOME
from splatgain.v8_write_pose import relative

DEST=HOME/"fields"
EXTRA=("camera_only","edit_old","edit_new")
ARMS=("separate",*LABELS,*EXTRA)
assert len(ARMS)==len(set(ARMS))==45


def versions(sample,stream,models):
    base=(sample["a"],sample["b"])
    origin=sample["pose"]
    yield "separate",base,origin,None
    for k,fields,t,ix in execute(sample,stream,evidence(sample,stream),models):
        if k=="full_joint_11":
            result=fields
            camera=t
        yield k,fields,t,ix
    yield "camera_only",propagate(sample,base,camera),camera,None
    yield "edit_old",(result[0],base[1]),origin,None
    yield "edit_new",(base[0],result[1]),camera,None


@torch.inference_mode()
def build(args,publish=True,scratch=None):
    assert args in CONDITIONS and publish==(scratch is None)
    init()
    models={(k,n):load(k,n) for k,n in NETS}
    stats=[]
    for motion in MOTION:
        label=key(*args,motion)
        sample,stream=get(*args,motion) if publish else scratch[motion]
        out=DEST/label
        if publish:
            out.mkdir(exist_ok=False,parents=True)
        ledger=[]
        poses={}
        expected=148+20*(len(sample["a"])+len(sample["b"]))
        for tag,fields,pose,chosen in versions(sample,stream,models):
            err=validate_motion(sample,pose,fields[1])
            assert err<.0001
            raw=pack(*(v.cpu().numpy()for v in fields))
            assert len(raw)==expected
            if publish:
                ledger.append(store(out,tag,raw,expected))
            poses[tag]=pose.cpu().numpy()
            step,turn=relative(sample["pose"],pose)
            stats.append(dict(scene=label,arm=tag,cameras=len(pose),points=sum(len(v)for v in fields),size=len(raw),
                    source_max_m=err,increment_mm=step,increment_mrad=turn,
                    rejected=int((chosen==0).sum())if chosen is not None else -1))
        assert tuple(poses)==ARMS
        for k in ("camera_only","edit_new"):
            assert np.array_equal(poses[k],poses["full_joint_11"])
        for k in ("edit_old","stay"):
            assert np.array_equal(poses[k],poses["separate"])
        assert np.array_equal(poses["independent"],poses["direct"])
        if publish:
            np.savez(out/"trajectory.npz",**poses)
            atomic(out/"sealed.json",ledger)
        print(label,len(poses),expected,flush=True)
    if publish:
        save("icl_fields_"+key(*args),stats)
    return stats


def trajectory(args):
    label=key(*args)
    task="icl_fields_"+key(*args[:-1])
    p=ROOT/f"receipts/{task}.json"
    assert sha(p)==json.loads((ROOT/"receipts/icl_fields.json").read_text())["done"][key(*args[:-1])]
    record=json.loads(p.read_text())
    home=DEST/label
    for name in ("sealed.json","trajectory.npz"):
        v=home/name
        assert record["outputs"][v.relative_to(ROOT).as_posix()]==sha(v)
    with np.load(home/"trajectory.npz",allow_pickle=False)as d:
        assert tuple(d.files)==ARMS
        return {k:d[k]for k in ARMS}


def queue():
    require()
    assert (ROOT/"receipts/icl_data.exit").read_text().strip()=="0"
    jobs={}
    for args in CONDITIONS:
        label=key(*args)
        files=[f"icl/fields/{label}_{m}/{f}" for m in MOTION for f in
               ("trajectory.npz","sealed.json",*(k+".bin"for k in ARMS))]
        jobs[label]=(set(),"v8_icl_fields",list(args),files+[f"results/icl_fields_{label}.csv"])
    run("icl_fields",jobs,4)
    save("icl_fields",[r for a in CONDITIONS for r in read(ROOT/("results/icl_fields_"+key(*a)+".csv"))])


if __name__=="__main__":
    os.umask(0o077)
    build(tuple(sys.argv[1:]))if sys.argv[1:]else queue()
