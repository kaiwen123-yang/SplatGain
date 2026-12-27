"""New complete foreground clocks with the same camera solver for both sides.

Only the prescribed tracker and backend command options differ from the V3BM
clock. Every invocation must reproduce the independently materialized file.
"""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import os
import json
import sys
import subprocess
from experiments import v3bs_maps as symmetric,v3bn_maps as coarse
from experiments import v3bh_pipeline as base
from experiments.v3bh_pipeline import bench,prior,PROGRAM,METHODS,ROOT,digest,read,publish
from experiments.v3bm_clock import EXE
from experiments.v3bt_plan import ORDER,CONFIG,REGIMES,THREADS

HOME=ROOT/"shared_front"
BACKEND="3be9b6700dfaf1de8b3f4bcb87d49c4f26c95b071caba91e686ea62b4fafd18f"
STANDARD=bench.execute
PIPE=base.execute
RAW=bench.TRACKS["raw"]


def origin(regime):
    assert regime in REGIMES
    return symmetric if regime=="symmetric" else coarse


def options(cmd,regime):
    args=list(cmd)
    args[args.index("--threads")+1]=str(THREADS)
    args+=["--refit","direct"]
    if regime=="symmetric":
        args+=["--alignment","symmetric"]
    return args


def bind(regime):
    factory=origin(regime)
    d=HOME/"sources"/regime
    d.mkdir(exist_ok=True,parents=True)
    assert digest(EXE)==BACKEND
    for key in ("data","tracks"):
        if not (d/key).exists():
            (d/key).symlink_to(RAW/key,target_is_directory=True)
        assert (d/key).samefile(RAW/key)
    for s in bench.DEV:
        previous=factory.ROOT/regime/"external"/s
        path=d/"external"/s
        path.mkdir(parents=True,exist_ok=True)
        entry,=[q for q in read(factory.OUT/"tracks.csv") if q["scene"]==s and q["mode"]==regime]
        assert digest(factory.BIN)==entry["tracker"]
        assert entry["refit"]=="direct"
        assert entry.get("alignment","off")==("symmetric" if regime=="symmetric" else "off")
        if not (path/"mav0").exists():
            (path/"mav0").symlink_to(previous/"mav0",target_is_directory=True)
        assert (path/"mav0").samefile(previous/"mav0")
        assert digest(previous/"full.npz")==entry["track"]
        assert digest(path/"mav0/gt_trajectory.csv")==entry["camera"]
        assert read(path/"mav0/rgb0/data.csv")==read(RAW/"external"/s/"mav0/rgb0/data.csv")
        ref={k:entry[k] for k in ("track","sensor","writes","camera")}
        publish(path,"verified",[ref])
        publish(path,"chain",[dict(ref,raw_path_sha=entry["registration"],tracker=entry["tracker"])])
    return d


def validate(arm,metadata,d,ref,original):
    source,concurrent,paged,profile=CONFIG[arm]
    plan=(*prior.PLAN[source][:3],profile,"mute" if arm=="mute" else "learned")
    with patch.dict(prior.PLAN,{arm:plan}):
        prior.check_output(arm,metadata,d,ref,original)
    assert metadata["paged"]==metadata["packed"]==metadata["deferred"]==1
    assert metadata["links"]>0 and (metadata["warm_s"]>0.)==(arm!="packed")


@contextmanager
def setup(regime):
    d=bind(regime)
    factory=origin(regime)
    def single(cmd,cwd,env,path,nv,gpu):
        if cmd[0]==factory.BIN:
            cmd=options(cmd,regime)
            env=dict(env,OMP_NUM_THREADS=str(THREADS))
        return STANDARD(cmd,cwd,env,path,nv,gpu)
    def pipe(register,cmd,env,work,concurrent,nv,gpu):
        assert register[0]==factory.BIN and cmd[0]==EXE
        register=options(register,regime)
        env=dict(env,OMP_NUM_THREADS=str(THREADS))
        cmd[cmd.index("--storage")+1]="packed"
        if work.name!="packed":
            cmd+=["--backend","warm"]
        if work.name=="mute":
            cmd[cmd.index("--policy")+1]="mute"
        return PIPE(register,cmd,env,work,concurrent,nv,gpu)
    with patch.multiple(base,BINARY=EXE,execute=pipe,confirm=validate,CONFIG=CONFIG,ORDER=ORDER):
        with patch.multiple(bench,BIN=PROGRAM,RULES=METHODS,ORDER=ORDER,trial=base.trial,TRACKS={"raw":d},
                            FRONT=factory.BIN,execute=single,OUT=ROOT/f"results/v3bt/{regime}",
                            STORE=HOME/"clock"/regime):
            yield


def verify_front(regime,series):
    proofs=[]
    for r in series:
        s,a=r["scene"],r["arm"]
        d=bench.STORE/"raw"/("r"+str(r["rep"]))/s/a
        head=d/"front.log"
        body=json.loads(head.read_text())
        tag,=[q for q in read(origin(regime).OUT/"tracks.csv") if q["scene"]==s and q["mode"]==regime]
        assert body["refit"]=="direct" and body["writes"]==int(r["writes"])
        for k in ("tested","sampled","connected","steps","located","scheduled","long_edges"):
            assert str(body[k])==tag[k]
        if regime=="symmetric":
            assert body["alignment"]=="symmetric" and int(tag["adjusted"])==body["adjusted"]
        assert r["camera"]==tag["camera"] and r["sensor"]==tag["sensor"]
        raw=digest(d/"tracker/registration.csv")
        assert raw==tag["registration"] and digest(d/"stdout.log")==r["log"]
        proofs.append(dict(scene=s,regime=regime,arm=a,rep=r["rep"],tracker=r["tracker"],
                threads=THREADS,registration=raw,receipt=digest(head),**body))
    return proofs


def pilot(regime):
    import pynvml as nv
    nv.nvmlInit()
    result=[]
    try:
        gpu=nv.nvmlDeviceGetHandleByIndex(0)
        path=HOME/"probe"/regime
        with patch.object(bench,"STORE",path):
            for i,a in enumerate(("go","prepared","pool","mute","compact","four")):
                result.append(base.trial("raw","1_desk2",a,0,i,nv,gpu))
            assert len({(t["camera"],t["sensor"],t["writes"],t["track"]) for t in result})==1
            result=[{k:str(v) for k,v in row.items()} for row in result]
            checked=verify_front(regime,result)
            assert len({q["registration"] for q in checked})==1
            publish(path,"times",result)
            publish(path,"front",checked)
            publish(path,"details",base.details(result))
    finally:
        nv.nvmlShutdown()


if __name__=="__main__":
    assert __debug__
    op,regime=sys.argv[1:]
    with setup(regime):
        if op=="pilot":
            pilot(regime)
        elif op=="run":
            bench.run("raw")
            table=read(bench.OUT/"raw_times.csv")
            publish(bench.OUT,"raw_details",base.details(table))
            publish(bench.OUT,"raw_front",verify_front(regime,table))
        elif op=="score":
            bench.check("raw")
        else:
            raise ValueError(op)
