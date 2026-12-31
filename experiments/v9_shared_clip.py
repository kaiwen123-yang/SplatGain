"""Separate, unscreened single-recording clock under shared GPU occupancy.

This experiment reports concurrent processes explicitly. It does not supply
observations to, or alter the admission policy of, the isolated session.
"""
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from unittest.mock import patch

from experiments.v4_queue import ROOT,run,atomic,sha
from experiments.v4_sources import TUM,read
from experiments.v4_controls import save
from experiments import v9_clip as clip
from experiments.v8_deployment import usage

DEST=ROOT/"v9/shared_clip"
TAG="v9_shared_clip"


def profile(cmd,log,nv,device,dispatcher):
    import psutil
    data=usage()
    low=resource.getrusage(resource.RUSAGE_CHILDREN)
    start_energy=nv.nvmlDeviceGetTotalEnergyConsumption(device)
    samples=ours=other=unknown=concurrent=host=reserved=pre=0
    seen=set()
    clients=nv.nvmlDeviceGetComputeRunningProcesses(device)
    pre=sum(q.usedGpuMemory for q in clients if q.pid!=dispatcher)
    with log.open("xb")as f:
        tic=time.monotonic()
        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
        leader=psutil.Process(proc.pid)
        while proc.poll()is None:
            try:
                kids=[leader,*leader.children(recursive=True)]
                seen.update(x.pid for x in kids)
                own=foreign=flag=0
                for item in nv.nvmlDeviceGetComputeRunningProcesses(device):
                    if item.pid==dispatcher:
                        reserved=max(reserved,item.usedGpuMemory)
                        continue
                    if item.pid not in seen:
                        try:
                            if any(p.pid==proc.pid for p in psutil.Process(item.pid).parents()):
                                seen.add(item.pid)
                            else:
                                foreign+=item.usedGpuMemory
                        except (psutil.AccessDenied,psutil.NoSuchProcess):
                            flag=1
                    if item.pid in seen:
                        own+=item.usedGpuMemory
                host=max(host,sum(x.memory_info().rss for x in kids))
                ours=max(ours,own)
                other=max(other,foreign)
                concurrent+=int(foreign>0)
                unknown+=flag
                samples+=1
            except psutil.NoSuchProcess:
                pass
            time.sleep(.01)
        total=time.monotonic()-tic
    energy=nv.nvmlDeviceGetTotalEnergyConsumption(device)-start_energy
    high=resource.getrusage(resource.RUSAGE_CHILDREN)
    final=usage()
    assert proc.returncode==0 and samples>0 and ours>0
    return dict(process_s=total,cpu_s=(high.ru_utime+high.ru_stime-low.ru_utime-low.ru_stime),
                peak_mib=ours/2**20,host_bytes=host,gpu_j=.001*energy,
                group_usage_usec=final["usage_usec"]-data["usage_usec"],samples=samples,foreign=concurrent,
                unknown=unknown,dispatcher_mib=reserved/2**20,start_other_mib=pre/2**20,
                peak_other_mib=other/2**20)


def collect(dispatcher):
    import pynvml as nv
    from experiments.v3x_clock import BINARY
    from experiments.v3af_clock import PARAMS,CONFIG
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(clip.external.BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    assert DEST!=ROOT/"v9/solo"
    DEST.mkdir(exist_ok=True,parents=True)
    entries=[]
    nv.nvmlInit()
    try:
        card=nv.nvmlDeviceGetHandleByIndex(0)
        for j in clip.REPEATS:
            for i,(s,k)in enumerate(clip.order(j)):
                folder=clip.directory(s,k,j)
                check=folder/"verified.json"
                if check.exists():
                    row=json.loads(check.read_text())
                    assert all(row[t]==v for t,v in clip.verify(s,k,j).items())and row["position"]==i
                else:
                    assert not folder.exists()
                    command=clip.command(s,k,j)
                    if k=="go":
                        assert command[3]=="experiments.v9_clip"
                        command[3]="experiments.v9_shared_clip"
                    info=profile(command,DEST/f"{s}_{k}_{j}.log",nv,card,dispatcher)
                    row=dict(**clip.verify(s,k,j),position=i,**info)
                    atomic(check,row)
                print("checked",j,s,k,row["process_s"],row["foreign"],row["unknown"],flush=True)
                entries.append(row)
    finally:
        nv.nvmlShutdown()
    save(TAG,entries)


def queue():
    from experiments.v9_between import interval
    assert (ROOT/"receipts/v9_native.exit").read_text().strip()=="0"
    observed=interval()
    assert observed
    if observed=="closed"and (ROOT/"log/v9_clip.out").exists():
        while not (ROOT/"receipts/v9_clip.exit").exists():
            time.sleep(5.)
    files=["results/"+TAG+".csv"]
    known={r["scene"]:int(r["writes"])for r in read(clip.batch.raw.V7/"results/stream_serial.csv")}
    for j in clip.REPEATS:
        for s,k in clip.order(j):
            path=clip.directory(s,k,j).relative_to(ROOT).as_posix()
            files.append(path+"/verified.json")
            if k=="go":
                files.append(path+f"/{s}/goRun/gs/merged/iteration_{known[s]}/point_cloud.ply")
            else:
                files.extend(path+"/"+f for f in ("0000/field.bin","0000/seed.sg16","0000/result.json","session.json"))
    jobs={"time":(set(),"v9_shared_clip",["time"],files)}
    for s in TUM:
        jobs[s]=({"time"},"v9_shared_clip",["score",s],[f"results/{TAG}_read_{s}.csv"])
    run(TAG,jobs,4)
    save(TAG+"_read",[q for s in TUM for q in read(ROOT/f"results/{TAG}_read_{s}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    with patch.object(clip,"DEST",DEST):
        if len(sys.argv)==1:
            queue()
        elif sys.argv[1]=="time":
            collect(os.getppid())
        elif sys.argv[1]=="external":
            _,_,s,j=sys.argv
            assert s in TUM and int(j)in clip.REPEATS
            clip.external.OUT=DEST/s
            clip.external.TUM=(s,)
            clip.external.worker("go",int(j))
        else:
            _,kind,s=sys.argv
            assert kind=="score"and s in TUM
            def save_shared(key,rows):
                assert key=="v9_clip_read_"+s
                save(TAG+"_read_"+s,rows)
            with patch.object(clip,"save",save_shared):
                clip.grade(s)
