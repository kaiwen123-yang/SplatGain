"""Measure one-sequence look-ahead, sparse re-encoding alone and the original mass procedure."""
import fcntl
import json
import os
import sys
from unittest.mock import patch

from experiments import v8_budget as raw,v8_context_clock as parent
from experiments.v4_queue import ROOT,sha,run
from experiments.v4_controls import save
from experiments.v4_sources import read,TUM
from experiments.v8_deployment import monitor

RESULT="prefetch_clock"
OUT=ROOT/RESULT
REPS=tuple(range(8))
ORDER=("go","ahead","serial","sparse","moderate")
CHANNELS={k:3 for k in ORDER[1:]}
MODES={k:(160,16,8,"directional")for k in CHANNELS}
STRENGTH={k:(.25 if k=="moderate"else 1.) for k in CHANNELS}
PERM=(ORDER,("moderate","serial","ahead","go","sparse"),
      ("sparse","go","ahead","moderate","serial"),("serial","moderate","sparse","ahead","go"))


def rotation(j):
    i=j%4
    return TUM[i:]+TUM[:i],PERM[i] if j<4 else PERM[i][::-1]


def request(j,name,order):
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v8_prefetch_clock","external",str(j)]
    cmd=parent.request(j,name,order)
    if name in ("ahead","moderate"):
        cmd.append("--prefetch")
    elif name=="sparse":
        cmd.append("--compact")
    return cmd


def inspect(j,name,order,info,energy):
    rows=parent.verify(j,name,order,info,energy)
    if name=="go":
        for v in rows:
            v.update(mean_before_s=0.,lookahead=0,sparse=0)
    else:
        report=json.loads((raw.directory(j,name)/"session.json").read_text())
        ahead=int(name in ("ahead","moderate"))
        assert report.get("prefetch",0)==ahead and bool(report.get("sparse"))==(name!="serial")
        for v,x in zip(rows,report["records"],strict=True):
            v.update(mean_before_s=x.get("precompute_s",0.),lookahead=ahead,sparse=int(name!="serial"))
            assert bool(v["mean_before_s"]>0.)==bool(ahead)
    return rows


def queue():
    for name in ("context_clock","address_sizes"):
        assert (ROOT/f"receipts/{name}.exit").read_text().strip()=="0"
    assert sha(parent.LIB)==json.loads((parent.LIB.parent/"module.json").read_text())["module"]
    assert sha(parent.old.LIB)==json.loads((parent.old.LIB.parent/"code.json").read_text())["binary"]
    assert not OUT.exists()
    for j in REPS:
        names=rotation(j)[1]
        assert sorted(names)==sorted(ORDER) and abs(names.index("go")-names.index("ahead"))==1
    jobs={"time":(set(),"v8_prefetch_clock",["measure"],[f"results/{RESULT}.csv"])}
    for s in TUM:
        jobs[s]=({"time"},"v8_prefetch_clock",["score",s],[f"results/{RESULT}_score_{s}.csv"])
    run(RESULT,jobs,4)
    save(RESULT+"_score",[r for s in TUM for r in read(ROOT/f"results/{RESULT}_score_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    with patch.multiple(parent,OUT=OUT,ORDER=ORDER,CHANNELS=CHANNELS,STRENGTH=STRENGTH),patch.multiple(
            raw,OUT=OUT,ORDER=ORDER,MODES=MODES,REPS=REPS,RESULT=RESULT,request=request,profile=monitor):
        if len(sys.argv)==1:
            queue()
        elif sys.argv[1]=="measure":
            verifier=raw.verify
            def dispatch(*args):
                with patch.object(raw,"verify",verifier):
                    return inspect(*args)
            with patch.object(raw,"verify",dispatch),(ROOT/"log/meter.lock").open("a")as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                raw.measure(rotation=rotation)
        elif sys.argv[1]=="external":
            j=int(sys.argv[2])
            raw.cold.OUT=OUT
            if j>=4:
                raw.cold.TUM=rotation(j)[0]
            raw.cold.worker("go",j)
        elif sys.argv[1]=="score":
            parent.score(sys.argv[2],RESULT)
        else:
            raise ValueError("unregistered experiment")
