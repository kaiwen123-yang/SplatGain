"""Fixed crossed tables for positioning effects. Data never return to the pose or mapping code."""
from collections import Counter
from pathlib import Path
import json
import os
import sys
import numpy as np
import torch
from experiments import v5_score as scoring
from experiments.v7_map import ROOT,setup,read,emit,run,sha
from experiments.v7_prior_pose import load,FOLDS
from experiments.v7_relocate import saved,VERSIONS
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode

STAGE="prior_score"


def frozen(s,tag="protected"):
    folder=ROOT/"route_eval/direct/maps"/s
    r,=[row for row in json.loads((folder/"sealed.json").read_text())if row["arm"]==tag]
    file=folder/(tag+".sgx")
    assert r["field"]==sha(file)
    return file


def scene(p):
    from experiments.v3w_quality import planes
    if p.suffix==".sgx":
        return planes(scoring.device(decode(p.read_bytes())))
    if p.suffix==".ply":
        from experiments.v3h_render import scene
        return scene(p)
    raise ValueError("unrecognized field")


@torch.inference_mode()
def paired(fold,choices):
    setup()
    torch.cuda.set_per_process_memory_fraction(.098)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    from experiments.v3o_controls import metric
    cnn=metric()
    s="lap"+str(fold)
    meta=load(fold)
    assert all(len(poses)==len(meta["order"])and np.array_equal(np.isfinite(poses),np.isfinite(meta["baseline"]))
               for _,p,poses in choices)
    assert choices[0][1]==frozen(s) and np.array_equal(choices[0][2],meta["baseline"],equal_nan=True)
    # The same camera, renderer and RGB-D masks are used for every entry in a column.
    fields={p:scene(p)for p in dict.fromkeys(p for _,p,_ in choices)}
    totals={name:Counter()for name,_,_ in choices}
    assert len(totals)==len(choices)
    pending=[]
    views=channels=lost=0
    def flush():
        nonlocal views,channels,lost
        section=slice(views,views+len(pending))
        initial=scoring.geometry(pending)
        raw=np.stack([q[0]for q in pending])
        assert np.array_equal(raw,meta["baseline"][section],equal_nan=True)
        ref=None
        for name,p,poses in choices:
            actual=poses[section].copy()
            actual[~meta["valid"][section]]=np.eye(4)
            inverse=scoring.device(np.linalg.inv(actual).astype("f"))
            if ref is None:
                assert torch.equal(initial[1],inverse)
            ctx=(initial[0],inverse,*initial[2:])
            values,ref,_,_=scoring.score_batch(fields[p],ctx,cnn,ref)
            for k,v in values.items():
                totals[name][k]=totals[name][k]+v
        channels+=initial[2].numel()
        lost+=int(initial[-1].sum())
        views+=len(pending)
        pending.clear()
        if views%60==0:
            print(s,views,torch.cuda.max_memory_allocated())
    for item in scoring.probes(s):
        pending.append(item)
        if len(pending)==scoring.BATCH:
            flush()
    if pending:
        flush()
    assert views==len(meta["order"])and lost==int((~meta["valid"]).sum())
    rows=[scoring.result(s,k,v,views,channels,lost)for k,v in totals.items()]
    original,=[t for t in read(ROOT/"route_eval/direct/results"/f"panel_{s}.csv")if t["arm"]=="protected"]
    assert all(int(original[k])==rows[0][k]for k in
          ("ok10","ok2","close","miss","distant","valid","edge","sse","r3_hit","r7_hit"))
    assert all(t["ok10"]-rows[0]["ok10"]==t["net"] for t in rows)
    return rows


def score(fold):
    trajectory=saved(fold)
    file=frozen("lap"+str(fold))
    names=["identity",*(tag for tag in VERSIONS if tag!="identity")]
    results=paired(fold,[(tag,file,trajectory[tag])for tag in names])
    emit.save(f"{STAGE}_{fold}",results)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        score(int(sys.argv[1]))
    else:
        verify_group(ROOT,"pose_service",3)
        tasks={str(n):(set(),"v7_pose_table",[str(n)],[f"results/{STAGE}_{n}.csv"])for n in FOLDS}
        run(STAGE,tasks,2)
        emit.save(STAGE,[r for n in FOLDS for r in read(ROOT/f"results/{STAGE}_{n}.csv")])
