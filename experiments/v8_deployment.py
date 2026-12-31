"""Full cold process cost and true readback of the protected editor, external solver and no editor."""
import fcntl
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_native import NATIVE,verify as binaries
from experiments import v8_budget as raw

OUT=ROOT/"deployment"
MODES={k:(160,16,8,"protected")for k in ("odds","outer","none")}
ORDER=("go",*MODES)
WORKERS=16
CHUNK=32
BATCH=2
_check=raw.verify
_profile=raw.profile


def command(kind,order,destination):
    from experiments.v3ad_sensor import source_folder
    args=[sys.executable,"-B","-m","splatgain.v8_deploy","--input",*(source_folder(s,4)for s in order),
          "--destination",destination,"--native",NATIVE,"--kind",kind,"--threads",str(WORKERS),
          "--chunk",str(CHUNK),"--workers","4","--color-batch",str(BATCH)]
    if kind!="none":
        path=ROOT/"residual_fit"/kind/"11"
        rec=json.loads((path/"verified.json").read_text())
        assert rec["kind"]==kind and rec["step"]==480 and rec["seed"]==11
        args.extend(["--weights",path/"model.pt","--sha256",rec["net"]])
    return args


def request(j,name,order):
    if name=="go":
        return [sys.executable,"-B","-m","experiments.v8_deployment","external",str(j)]
    return command(name,order,raw.directory(j,name))


def verify(j,name,order,info,energy):
    metadata=binaries()
    if name!="go":
        folder=raw.directory(j,name)
        rec=json.loads((folder/"session.json").read_text())
        assert rec["kind"]==name and rec["ratio"]==.65 and rec["threads"]==WORKERS
        assert rec["clearance"]==metadata["guard.so"] and rec["adjoint"]==metadata["adjoint.so"]
        assert rec["color_batch"]==BATCH and rec["chunk"]==CHUNK and rec["support_threads"]==4
        for i,r in enumerate(rec["records"]):
            d=folder/f"{i:04d}"/"tracker/mav0"
            assert not (d/"fine.bin").exists()and not (d/"links.f64").exists()
            assert (r["groups"]==0)==(name=="none") and r["max_error"]>=0.
    path=f"residual_fit/{name}/11/model.pt"if name!="none" else None
    return _check(j,name,order,info,energy,checkpoint=path,tracker=metadata["track"],seed=metadata["seed.so"])


def usage():
    f=Path("/sys/fs/cgroup/cpu.stat")
    if not f.is_file():
        return {}
    return {k:int(v)for k,v in (row.split()for row in f.read_text().splitlines())}


def monitor(*args):
    before=usage()
    result=_profile(*args)
    after=usage()
    for k in ("usage_usec","nr_throttled","throttled_usec"):
        result["group_"+k]=after[k]-before[k]if k in after and k in before else ""
    return result


def queue():
    binaries()
    for tag in ("residual_fit","residual_maps","compact_seed"):
        assert (ROOT/"receipts"/(tag+".exit")).read_text().strip()=="0"
    tasks={"time":(set(),"v8_deployment",["measure"],["results/deployment.csv"])}
    for s in raw.TUM:
        tasks[s]=({"time"},"v8_deployment",["score",s],[f"results/deployment_score_{s}.csv"])
    run("deployment",tasks,4)
    save("deployment_score",[v for s in raw.TUM for v in read(ROOT/f"results/deployment_score_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    with patch.multiple(raw,OUT=OUT,ORDER=ORDER,MODES=MODES,RESULT="deployment",
                        request=request,verify=verify,profile=monitor):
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
