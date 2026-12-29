"""Retest the exact exported inference weights, including a single-sequence cold control."""
import csv
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess as sp
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from experiments import v7_cycle as cold
from experiments.v7_sprint import early

ROOT=cold.ROOT
TUM=cold.TUM
OUT=ROOT/"complete"
SINGLE=ROOT/"independent"
cold.TAGS=("go","protected","links")
cold.OUT=OUT


def bundle():
    with (ROOT/"results/inference.csv").open()as f:
        rec,=csv.DictReader(f)
    return ROOT/"inference"/rec["file"],rec["sha256"]


def worker(tag,j):
    if tag=="go":
        cold.worker("go",j)
        return
    folder=OUT/str(j)/tag
    order=TUM[j:]+TUM[:j]
    results=[]
    start=time.monotonic()
    with ThreadPoolExecutor(1)as front,ThreadPoolExecutor(1)as seeds:
        tracker=[front.submit(cold.front,folder/s,s,False) for s in order]
        futures=[seeds.submit(early,t,folder/s)for t,s in zip(tracker,order,strict=True)]
        from splatgain import v7_service as service
        from splatgain.v3x_compact import unpack
        import torch
        service.initialize()
        net=service.load_weights(*bundle())
        torch.cuda.synchronize()
        prepare=time.monotonic()-start
        for s,job,f in zip(order,tracker,futures,strict=True):
            track=job.result()
            d=folder/s
            t=time.monotonic()
            c,z,k,T,e=service.unpack_stream(d/"tracker/mav0")
            g=unpack(f.result().read_bytes())
            field=service.map_inputs(net,c,z,k,T,g,e,tag)
            (d/"field.sgx").write_bytes(field)
            del field,c,z,k,T,e,g
            stop=time.monotonic()
            results.append(dict(scene=s,track_s=track,prepare_s=prepare,map_s=stop-t,ready_s=stop-start))
    (folder/"time.json").write_text(json.dumps(results))


def single(s,j):
    # The standalone reference CLI has exactly one map lifetime.
    cold.TUM=(s,)
    cold.OUT=SINGLE
    cold.worker("go",j)


def singles(name="independent",worker="v7_complete"):
    import psutil
    import pynvml as nv
    from experiments.v4_queue import atomic
    from experiments.v4_controls import save
    from experiments.v3ad_sensor import source_folder
    from experiments.v3af_clock import PARAMS,CONFIG
    from experiments.v3x_clock import BINARY
    from experiments.v4_queue import sha
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(cold.BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    weights,code=bundle()
    nv.nvmlInit()
    card=nv.nvmlDeviceGetHandleByIndex(0)
    records=[]
    for j in range(3):
        for i in range(4):
            s=TUM[(i+j)%4]
            for a in (("protected","go")if (i+j)%2==0 else ("go","protected")):
                folder=SINGLE/str(j)/a
                d=folder/s
                folder.mkdir(exist_ok=True,parents=True)
                rec=folder/(s+".json")
                if rec.exists():
                    record=json.loads(rec.read_text())
                    assert record["map_id"]==sha(cold.artifact(d,a))
                    records.append(record)
                    continue
                assert not d.exists()
                if a=="go":
                    cmd=[sys.executable,"-B","-m","experiments."+worker,"go",s,str(j)]
                else:
                    cmd=[sys.executable,"-B","-m","splatgain.v7_service","--input",source_folder(s,4),
                         "--output",d,"--weights",weights,"--sha256",code,"--policy",a,"--build-root",ROOT,"--threads","20"]
                samples=[]
                before=resource.getrusage(resource.RUSAGE_CHILDREN)
                with (folder/(s+".log")).open("xb")as log:
                    start=time.monotonic()
                    child=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT)
                    task=psutil.Process(child.pid)
                    while child.poll()is None:
                        try:
                            apps=[task,*task.children(recursive=True)]
                            pids={p.pid for p in apps}
                            jobs=nv.nvmlDeviceGetComputeRunningProcesses(card)
                            samples.append((sum(t.usedGpuMemory for t in jobs if t.pid in pids)/2**20,
                                        int(any(t.pid not in pids for t in jobs)),sum(p.memory_info().rss for p in apps)))
                        except psutil.NoSuchProcess:
                            pass
                        time.sleep(.01)
                    wall=time.monotonic()-start
                after=resource.getrusage(resource.RUSAGE_CHILDREN)
                assert child.returncode==0 and samples,(s,j,a,child.returncode)
                cost=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
                peak,other,rss=map(max,zip(*samples))
                info=cold.review(d,a,s)
                record=dict(scene=s,rep=j,arm=a,order=len(records),process_s=wall,cpu_s=cost,peak_mib=peak,other=other,rss=rss,**info)
                atomic(rec,record)
                records.append(record)
                print(a,j,s,round(wall,5),peak,other)
    nv.nvmlShutdown()
    save(name+"_batch",records)


def evaluate(s,name="independent"):
    from unittest.mock import patch
    from experiments import v4_read
    from experiments.v4_controls import save
    from experiments.v4_sources import read
    from splatgain.v5_wire import decode
    rows=[q for q in read(ROOT/"results"/(name+"_batch.csv"))if q["scene"]==s]
    assert len(rows)==6
    fields=[(q["arm"]+"_"+q["rep"],cold.artifact(SINGLE/q["rep"]/q["arm"]/s,q["arm"]),q["map_id"])for q in rows]
    with patch.object(v4_read,"unpack",decode):
        result=v4_read.evaluate(s,fields,SINGLE/"views"/s,"symmetric")
    save(name+"_"+s,result)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1]in ("complete","independent"):
        from experiments.v4_controls import save
        from experiments.v4_queue import run
        from experiments.v4_sources import read
        mode=sys.argv[1]
        jobs={"time":(set(),"v7_complete",["time",mode],[f"results/{mode}_batch.csv"])}
        jobs.update({s:({"time"},"v7_complete",["read",mode,s],[f"results/{mode}_{s}.csv"])for s in TUM})
        run(mode,jobs,4)
        save(mode+"_maps",[r for s in TUM for r in read(ROOT/"results"/(mode+"_"+s+".csv"))])
    elif sys.argv[1]=="time":
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if sys.argv[2]=="complete":
                cold.timed("v7_complete","complete_batch")
            else:
                singles()
    elif sys.argv[1]=="worker":
        worker(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=="go":
        single(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[2]=="complete":
        cold.evaluate(sys.argv[3],"complete_batch","complete_")
    else:
        evaluate(sys.argv[3])
