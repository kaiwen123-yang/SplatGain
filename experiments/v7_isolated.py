"""Second block for the exported bundle. Sample other compute clients even after an idle start."""
import fcntl
import os
import sys
from experiments import v7_complete as service

cold=service.cold
ROOT=cold.ROOT
TUM=cold.TUM
cold.OUT=service.OUT=ROOT/"isolated"


def clock():
    import pynvml as nv
    import time
    nv.nvmlInit()
    device=nv.nvmlDeviceGetHandleByIndex(0)
    # Admission only. No job is suspended, interrupted or erased on later overlap.
    while nv.nvmlDeviceGetComputeRunningProcesses(device):
        time.sleep(5)
    nv.nvmlShutdown()
    with (ROOT/"log/meter.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cold.timed("v7_isolated","isolated_batch")


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        from experiments.v4_controls import save
        from experiments.v4_queue import run
        from experiments.v4_sources import read
        jobs={"time":(set(),"v7_isolated",["time"],["results/isolated_batch.csv"])}
        jobs.update({s:({"time"},"v7_isolated",["read",s],[f"results/isolated_{s}.csv"])for s in TUM})
        run("isolated",jobs,4)
        save("isolated_maps",[r for s in TUM for r in read(ROOT/"results"/("isolated_"+s+".csv"))])
    elif sys.argv[1]=="worker":
        service.worker(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=="time":
        clock()
    elif sys.argv[1]=="read":
        cold.evaluate(sys.argv[2],"isolated_batch","isolated_")
    else:
        raise ValueError(sys.argv[1])
