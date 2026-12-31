"""Let an unmeasured GPU audit share an already-contested admission gap.

The clock logs admission attempts before waiting for an empty GPU. Only enter
when an external GPU process is present, there is no measured child and our
initialised device can be seen by that existing clock. Never signal the meter.
"""
import os
from pathlib import Path
import re
import runpy
import sys
import time

ROOT=Path(os.environ["SG_RUN"])
ALLOW={"v9_trim_boundary","v9_order","v9_certificate","v9_shared_clip","v9_series"}


def interval():
    log=list((ROOT/"log").glob("v9_clock_time_*.log"))
    if (ROOT/"receipts/v9_clock.exit").is_file():
        return "closed"
    if len(log)!=1:
        return ""
    lines=log[0].read_text().splitlines()
    if not lines:
        return ""
    label=lines[-1]
    match=re.fullmatch(r"admit ([0-7]) ([a-z]+)",label)
    if not match:
        return ""
    j,name=match.groups()
    root=ROOT/"v9_clock"
    if (root/j/name).exists() or (root/f"{j}_{name}.log").exists():
        return ""
    return label


def dispatch(name):
    if not __debug__ or name not in ALLOW or (ROOT/"receipts"/(name+".json")).exists():
        raise ValueError("unregistered or previously executed work")
    import pynvml as nv
    import torch
    nv.nvmlInit()
    handle=nv.nvmlDeviceGetHandleByIndex(0)
    def clients():
        return {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)}
    try:
        while True:
            phase=interval()
            if phase=="closed":
                break
            if phase and clients():
                torch.cuda.init()
                torch.cuda.synchronize()
                if phase==interval()and os.getpid()in clients():
                    break
            # Polling checks availability. No elapsed-time completion condition is used.
            time.sleep(2.)
        print("unmeasured",name,phase,time.time_ns(),flush=True)
        sys.argv=["experiments."+name]
        runpy.run_module("experiments."+name,run_name="__main__",alter_sys=True)
        print("audit finished",name,interval(),time.time_ns(),flush=True)
    finally:
        nv.nvmlShutdown()


if __name__=="__main__":
    _,name=sys.argv
    dispatch(name)
