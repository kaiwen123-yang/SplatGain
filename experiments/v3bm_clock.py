"""Track-to-delivery resource experiment with on-device signed camera incidences."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import subprocess as sp
import json
import sys
import numpy as np
from experiments import v3bh_pipeline as base
from experiments.v3bh_pipeline import bench,prior,PROGRAM,METHODS,ROOT,digest,read,publish
from experiments.v3bm_plan import ORDER,PROGRAMS,PACKED,WARM,PROFILE,CONFIG
from splatgain.v3x_compact import unpack

FOLDER=ROOT/"compressed"
EXE=FOLDER/"native/sgrev"
EXECUTE=base.execute
VALIDATE=base.confirm


def execute(register,cmd,env,d,concurrent,nv,gpu):
    a=d.name
    if a in PACKED:
        idx=cmd.index("--storage")+1
        assert cmd[idx]=="paged"
        cmd[idx]="packed"
    if a in WARM:
        assert concurrent
        cmd+=["--backend","warm"]
    return EXECUTE(register,cmd,env,d,concurrent,nv,gpu)


def verify(arm,row,folder,reference,original):
    VALIDATE(arm,row,folder,reference,original)
    if arm!="old":
        assert row["packed"]==int(arm in PACKED)
        assert (row["warm_s"]>0.)==(arm in WARM)
        assert 0.<=row["warm_s"]<=row["init_s"]
        assert (row["links"]>0)==(arm in PACKED)
        assert row["links"]<=384*row["writes"]**2


@contextmanager
def setup(tag):
    assert tag in ("probe","paired","repeat")
    with patch.multiple(base,HOME=FOLDER,BINARY=EXE,execute=execute,confirm=verify,CONFIG=CONFIG,ORDER=ORDER):
        with patch.multiple(bench,BIN=PROGRAM,RULES=METHODS,ORDER=ORDER,trial=base.trial,
                            OUT=ROOT/f"results/v3bm/{tag}",STORE=FOLDER/"clock"/tag):
            yield


def details(rows):
    results=base.details(rows)
    for r in results:
        if r["arm"]=="old":
            r.update(packed=0,links=0,warm_s=0.)
    return results


def compare(group):
    results=[]
    for s,rep in sorted({(r["scene"],r["rep"]) for r in group}):
        d=bench.STORE/"raw"/("r"+str(rep))/s
        base_meta=json.loads((d/"old/stdout.log").read_text())
        base_val=unpack((d/"old/field.sg16").read_bytes())
        base_pose=np.fromfile(d/"old/return/poses.f32","<f4").astype("d")
        for a in PROGRAMS:
            item=json.loads((d/a/"stdout.log").read_text())
            assert all(item[k]==base_meta[k] for k in ("owner","source","sensor","camera","model","ray_hits","old","points"))
            data=unpack((d/a/"field.sg16").read_bytes())
            pose=np.fromfile(d/a/"return/poses.f32","<f4").astype("d")
            assert data.shape==base_val.shape and pose.shape==base_pose.shape
            diff=np.linalg.norm(base_val[:,:3]-data[:,:3],axis=1)
            r=dict(scene=s,rep=rep,arm=a,action_equal=int(base_meta["action"]==item["action"]),
               max_pose=abs(pose-base_pose).max(),mean_center_um=1.e6*diff.mean(),
               peak_center_mm=1.e3*diff.max(),birth_change=int(((data[:,10]>0.)!=(base_val[:,10]>0.)).sum()),
               different_opacity=int((data[:,10]!=base_val[:,10]).sum()))
            assert np.isfinite(diff).all() and r["max_pose"]<.002 and r["mean_center_um"]<250.
            results.append(r)
    return results


def pilot():
    import pynvml as nv
    nv.nvmlInit()
    observations=[]
    try:
        gpu=nv.nvmlDeviceGetHandleByIndex(0)
        for s in ("1_desk2","1_room"):
            for a in ("old",*[v for v in PROGRAMS if v!="old"]):
                observations.append(base.trial("raw",s,a,0,len(observations),nv,gpu))
    finally:
        nv.nvmlShutdown()
    rows=details(observations)
    checks=compare(observations)
    bench.OUT.mkdir(parents=True,exist_ok=True)
    publish(bench.OUT,"times",observations)
    publish(bench.OUT,"details",rows)
    publish(bench.OUT,"compared",checks)
    d=bench.STORE/"absent"
    p=sp.run([EXE,"--input",d/"unknown","--out",d/"delivery","--model",prior.recipe("au4")[0],
              "--backend","warm","--storage","packed","--source-ready","pipe"],input=b"",capture_output=True)
    assert p.returncode!=0 and not (d/"delivery").exists() and b"no successful" in p.stderr
    print("verified",len(observations),"real processes and no-output case",flush=True)


if __name__=="__main__":
    assert __debug__
    op,batch=sys.argv[1:]
    with setup(batch):
        if op=="pilot":
            pilot()
        elif op=="run":
            bench.run("raw")
            rows=read(bench.OUT/"raw_times.csv")
            publish(bench.OUT,"raw_details",details(rows))
            publish(bench.OUT,"compared",compare(rows))
        elif op=="score":
            bench.check("raw")
        else:
            raise ValueError(op)
