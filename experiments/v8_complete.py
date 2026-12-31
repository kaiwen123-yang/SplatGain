"""Repeat the entire four-scene benchmark, now including clearance and appearance fitting."""
import fcntl
import json
import os
import sys
from unittest.mock import patch
from experiments.v4_queue import ROOT, run, sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments import v8_budget as raw

OUT = ROOT/"complete"
MODES = {"guard":(160,16,8,"guard"),"joint":(160,16,8,"guard_rgb"),"unit":(160,16,8,"guard_unit")}
ORDER = ("go","joint","guard","unit")
_make = raw.request
_check = raw.verify


def request(j,name,order):
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v8_complete","external",str(j)]
    from experiments.v8_clearance import compile_lib
    shared=compile_lib()
    return [*_make(j,name,order),"--lean","--ratio",".65","--clearance",shared,
            "--support-threads","4","--color-batch","2"]


def verify(j,name,order,info,energy):
    if name!="go":
        from experiments.v8_clearance import compile_lib
        record=json.loads((raw.directory(j,name)/"session.json").read_text())
        assert record["lean"] and record["ratio"]==.65 and record["clearance"]==sha(compile_lib())
        assert record["support_threads"]==4 and record["color_batch"]==2
    return _check(j,name,order,info,energy)


def queue():
    tasks={"time":(set(),"v8_complete",["measure"],["results/complete.csv"])}
    for s in raw.TUM:
        tasks[s]=({"time"},"v8_complete",["score",s],[f"results/complete_score_{s}.csv"])
    run("complete",tasks,4)
    save("complete_score",[v for s in raw.TUM for v in read(ROOT/f"results/complete_score_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    with patch.multiple(raw,OUT=OUT,ORDER=ORDER,MODES=MODES,RESULT="complete",request=request,verify=verify):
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
            raise ValueError("unrecognized phase")
