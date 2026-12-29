"""Process-tree evidence for a running measurement. Never copy another process's command line."""
from collections import Counter
import json
import sys
import time
import os
import psutil
import pynvml as nv
from experiments.v4_queue import ROOT,atomic


def record(pid,label):
    assert label in ("quiet","native","batch","single")
    parent=psutil.Process(pid)
    assert any(arg.startswith("experiments.v7_")for arg in parent.cmdline())
    nv.nvmlInit()
    card=nv.nvmlDeviceGetHandleByIndex(0)
    tracked=set()
    names={}
    totals={}
    start=time.monotonic()
    while parent.is_running():
        try:
            workers=parent.children()
        except psutil.NoSuchProcess:
            break
        for task in workers:
            if task.pid not in names:
                names[task.pid]=len(names)
        active=names[workers[0].pid] if len(workers)==1 else -1
        line=totals.setdefault(active,Counter())
        line["ticks"]+=1
        fresh=set()
        try:
            fresh.update(t.pid for t in parent.children(recursive=True))
        except psutil.NoSuchProcess:
            break
        tracked.update(fresh)
        jobs=nv.nvmlDeviceGetComputeRunningProcesses(card)
        states=set()
        for t in jobs:
            if t.pid in fresh:
                states.add("member")
            elif t.pid in tracked:
                states.add("former_member")
            else:
                try:
                    if any(a.pid==parent.pid for a in psutil.Process(t.pid).parents()):
                        tracked.add(t.pid)
                        states.add("new_member")
                    else:
                        states.add("foreign")
                except (psutil.NoSuchProcess,psutil.AccessDenied):
                    states.add("unknown")
        for s in states:
            line[s]+=1
        time.sleep(.02)
    nv.nvmlShutdown()
    record=dict(elapsed=time.monotonic()-start,order=sorted(totals.items()))
    atomic(ROOT/"receipts"/(label+"_contenders.json"),record)
    print(json.dumps(record))


if __name__=="__main__":
    os.umask(0o077)
    record(int(sys.argv[1]),sys.argv[2])
