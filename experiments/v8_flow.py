"""Matched fresh-process test of the fixed-path colour operator and the actual benefit of the editor."""
import fcntl
import json
import os
import sys
from unittest.mock import patch
from experiments.v4_queue import ROOT, run, sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments import v8_budget as raw

OUT=ROOT/"flow"
MODES={"joint":(160,16,8,"guard_rgb"),"unit":(160,16,8,"guard_unit"),"untouched":(160,16,8,"guard_rgb")}
ORDER=("go",*MODES)
_check=raw.verify
BATCH=2
WORKERS=16


def command(name,order,destination):
    from experiments.v3ad_sensor import source_folder
    from experiments.v8_adjoint import compile_lib as color
    from experiments.v8_clearance import compile_lib as support
    width,limit,cap,mode=MODES[name]
    kind="none" if name=="untouched" else "joint"
    args=[sys.executable,"-B","-m","splatgain.v8_stream","--input",*(source_folder(s,4)for s in order),
          "--destination",destination,"--native",raw.V7/"stream_native","--kind",kind,
          "--mode",mode,"--limit",str(limit),"--cap",str(cap),"--width",str(width),
          "--lean","--ratio",".65","--clearance",support(),"--support-threads","4",
          "--color-batch",str(BATCH),"--threads",str(WORKERS),"--adjoint",color(),"--staged"]
    if kind!="none":
        base=ROOT/"refit"/kind/"11"
        meta=json.loads((base/"verified.json").read_text())
        assert meta["kind"]==kind and meta["step"]==480
        args.extend(["--weights",base/"model.pt","--sha256",meta["net"]])
    return args


def request(j,name,order):
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v8_flow","external",str(j)]
    return command(name,order,raw.directory(j,name))


def verify(j,name,order,info,energy):
    if name!="go":
        from experiments.v8_adjoint import compile_lib as color
        from experiments.v8_clearance import compile_lib as support
        record=json.loads((raw.directory(j,name)/"session.json").read_text())
        assert record["staged"] and record["lean"] and record["ratio"]==.65
        assert record["clearance"]==sha(support()) and record["adjoint"]==sha(color())
        assert record["support_threads"]==4 and record["color_batch"]==BATCH
        assert record["kind"]==("none" if name=="untouched" else "joint")
        assert all((r["groups"]==0)==(name=="untouched")for r in record["records"])
    model=None if name=="untouched" else "refit/joint/11/model.pt"
    return _check(j,name,order,info,energy,checkpoint=model)


def verify_adjoint():
    tests=read(ROOT/"results/adjoint.csv")
    assert len(tests)==48 and {tuple(v[k]for k in ("scene","weight","batch","bank"))for v in tests}=={
        (s,w,b,i)for s in raw.TUM for w in ("unit","anchor")for b in ("1","2","4")for i in ("0","1")}
    for r in tests:
        assert float(r["mean_error"])<1.e-6 and float(r["max_error"])<1.e-4 and int(r["max_code"])<=1


def queue():
    verify_adjoint()
    jobs={"time":(set(),"v8_flow",["measure"],["results/flow.csv"])}
    for s in raw.TUM:
        jobs[s]=({"time"},"v8_flow",["score",s],[f"results/flow_score_{s}.csv"])
    run("flow",jobs,4)
    save("flow_score",[v for s in raw.TUM for v in read(ROOT/f"results/flow_score_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    with patch.multiple(raw,OUT=OUT,ORDER=ORDER,MODES=MODES,RESULT="flow",request=request,verify=verify):
        if not sys.argv[1:]:
            queue()
        elif sys.argv[1]=="measure":
            with (ROOT/"log"/"meter.lock").open("a")as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                raw.measure()
        elif sys.argv[1]=="external":
            raw.cold.OUT=OUT
            raw.cold.worker("go",int(sys.argv[2]))
        elif sys.argv[1]=="score":
            raw.score(sys.argv[2])
        else:
            raise ValueError("unknown phase")
