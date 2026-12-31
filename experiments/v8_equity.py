"""Remeasure with deferred view projection, linear weights stored in BF16 and capped expansion."""
import os
import sys
from unittest.mock import patch
import fcntl
import json

from experiments import v8_budget as base
from experiments.v4_queue import ROOT, run
from experiments.v4_controls import save
from experiments.v4_sources import read

OUT = ROOT/"equity"
MODES = {"selected":(160,0,4,"learned"),"capped":(160,16,8,"learned"),
         "detail":(640,16,8,"learned")}
ORDER = ("go", *MODES)
_request = base.request
_verify = base.verify


def command(j, name, order):
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v8_equity","external",str(j)]
    ratio = 1.65 if name=="selected" else .65
    return [*_request(j,name,order),"--lean","--ratio",str(ratio)]


def verify(j,name,order,info,energy):
    if name!="go":
        d = base.directory(j,name)
        rec = json.loads((d/"session.json").read_text())
        assert rec["lean"] and rec["ratio"]==(1.65 if name=="selected" else .65)
    return _verify(j,name,order,info,energy)


def launch():
    jobs = {"time":(set(),"v8_equity",["measure"],["results/equity.csv"])}
    jobs.update({s:({"time"},"v8_equity",["score",s],[f"results/equity_score_{s}.csv"])for s in base.TUM})
    run("equity",jobs,4)
    save("equity_score",[r for s in base.TUM for r in read(ROOT/f"results/equity_score_{s}.csv")])


def setup():
    return patch.multiple(base,OUT=OUT,ORDER=ORDER,MODES=MODES,request=command,verify=verify,RESULT="equity")


if __name__=="__main__":
    os.umask(0o077)
    with setup():
        if not sys.argv[1:]:
            launch()
        elif sys.argv[1]=="measure":
            with (ROOT/"log"/"meter.lock").open("a")as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                base.measure()
        elif sys.argv[1]=="external":
            base.cold.OUT=OUT
            base.cold.worker("go",int(sys.argv[2]))
        elif sys.argv[1]=="score":
            base.score(sys.argv[2])
        else:
            raise ValueError("invalid phase")
