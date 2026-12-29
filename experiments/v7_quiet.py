"""Additional standalone-process clock in a reserved gap between the active training batches."""
import os
import sys
import fcntl
from experiments import v7_complete as proc

ROOT=proc.ROOT
NAME="quiet"
proc.SINGLE=ROOT/NAME


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        from experiments.v4_controls import save
        from experiments.v4_sources import read
        from experiments.v4_queue import run
        jobs={"time":(set(),"v7_quiet",["time"],["results/quiet_batch.csv"])}
        jobs.update({s:({"time"},"v7_quiet",["read",s],[f"results/quiet_{s}.csv"])for s in proc.TUM})
        run(NAME,jobs,4)
        save(NAME+"_maps",[r for s in proc.TUM for r in read(ROOT/"results"/(NAME+"_"+s+".csv"))])
    elif sys.argv[1]=="time":
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            proc.singles(NAME,"v7_quiet")
    elif sys.argv[1]=="go":
        proc.single(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=="read":
        proc.evaluate(sys.argv[2],NAME)
    else:
        raise ValueError(sys.argv[1])
