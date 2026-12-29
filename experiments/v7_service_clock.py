"""Process-bound timing of serial, pipelined and independent recordings with workload lineage."""
import os
import sys
import json
import resource
import fcntl
from pathlib import Path
import time
import subprocess
from experiments import v7_cycle as raw

ROOT=raw.ROOT
TUM=raw.TUM
STORE=ROOT/"clock_stream"
BLOCK=("go","low","protected","serial")
SINGLE=("go","single")
TRACKER="c2ea3356f0aa80686df0f53e3bfb5e57146bc145022e57650700b1122ad67cf3"
SEED="76000968b0c9967d71b9912d129c9cc14f00da977e786dc8442d9a9191d35c8a"


def external(j,scene):
    raw.OUT=STORE/("solo"if scene else "bulk")
    if scene:
        raw.TUM=(scene,)
        raw.OUT/=str(scene)
    raw.worker("go",j)


def profile(cmd,log,nv,card):
    import psutil
    # Wait for admission only. Do not interrupt an already running job for another client.
    while any(c.pid!=os.getpid() for c in nv.nvmlDeviceGetComputeRunningProcesses(card)):
        time.sleep(5.)
    totals=[0,0,0,0,0]
    tracked=set()
    usage=resource.getrusage(resource.RUSAGE_CHILDREN)
    with log.open("xb")as stream:
        start=time.monotonic()
        proc=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
        main=psutil.Process(proc.pid)
        while proc.poll() is None:
            try:
                tree=[main,*main.children(recursive=True)]
                tracked.update(p.pid for p in tree)
                jobs=nv.nvmlDeviceGetComputeRunningProcesses(card)
                ours=0
                foreign=unknown=0
                for q in jobs:
                    if q.pid not in tracked:
                        try:
                            if any(p.pid==proc.pid for p in psutil.Process(q.pid).parents()):
                                tracked.add(q.pid)
                            else:
                                foreign=1
                        except (psutil.NoSuchProcess,psutil.AccessDenied):
                            unknown=1
                    if q.pid in tracked:
                        ours+=q.usedGpuMemory
                memory=sum(p.memory_info().rss for p in tree)
                totals=[totals[0]+1,max(totals[1],ours),max(totals[2],memory),totals[3]+foreign,totals[4]+unknown]
            except psutil.NoSuchProcess:
                pass
            time.sleep(.01)
        elapsed=time.monotonic()-start
    after=resource.getrusage(resource.RUSAGE_CHILDREN)
    assert proc.returncode==0 and totals[0]>0
    cpu=after.ru_utime+after.ru_stime-usage.ru_utime-usage.ru_stime
    return dict(process_s=elapsed,peak_mib=totals[1]/2**20,host_bytes=totals[2],cpu_s=cpu,
                samples=totals[0],foreign=totals[3],unknown=totals[4])


def root(mode,a,j,s):
    folder=STORE/mode
    if mode=="solo":
        folder=folder/s
    return folder/str(j)/a


def output(mode,a,j,s,position):
    folder=root(mode,a,j,s)
    return raw.artifact(folder/s,"go")if a=="go"else folder/f"{position:04d}/field.sgx"


def measure():
    import pynvml as nv
    from experiments.v4_queue import sha,atomic
    from experiments.v4_controls import save
    from experiments.v7_stream_test import command,verify
    from experiments.v3af_clock import PARAMS,CONFIG
    from experiments.v3x_clock import BINARY
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(raw.BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    assert sha(ROOT/"stream_native/track")==TRACKER and sha(ROOT/"stream_native/seed.so")==SEED
    nv.nvmlInit()
    card=nv.nvmlDeviceGetHandleByIndex(0)
    STORE.mkdir(exist_ok=True,parents=True)
    def one(mode,a,j,order,index):
        s=order[0]
        folder=root(mode,a,j,s)
        name=f"{mode}_{a}_{j}_{s}"
        capture=STORE/(name+".json")
        if capture.exists():
            data=json.loads(capture.read_text())
            assert all(sha(output(mode,a,j,v,i))==r["map_id"]for i,(v,r)in enumerate(zip(order,data,strict=True)))
            return data
        folder.parent.mkdir(exist_ok=True,parents=True)
        overlap=a in ("low","protected")
        if a=="go":
            folder.mkdir()
            cmd=[sys.executable,"-B","-m","experiments.v7_service_clock","external",str(j)]
            if mode=="solo":
                cmd.append(s)
        else:
            cmd=command(folder,"protected",order,overlap)
            if a=="low":
                cmd+=["--mapping-width","160","--no-links"]
        info=profile(cmd,STORE/(name+".log"),nv,card)
        records=[]
        if a=="go":
            spans=json.loads((folder/"time.json").read_text())
            assert [t["scene"]for t in spans]==list(order)
            loading=0.
        else:
            spans=verify(folder,"overlap"if overlap else "serial",order)
            meta=json.loads((folder/"session.json").read_text())
            assert meta["width"]==(160 if a=="low"else 640) and meta["links"]==(a!="low")
            loading=meta["load_s"]
        for i,(q,t) in enumerate(zip(order,spans,strict=True)):
            file=output(mode,a,j,q,i)
            if a=="go":
                x=raw.review(folder/q,"go",q)
            else:
                x=dict(sensor=t["sensor"],camera=t["camera"],writes=t["writes"],points=t["points"],
                       inner_s=0.,map_id=t["field"],size=t["bytes"])
            assert x["map_id"]==sha(file)
            records.append(dict(mode=mode,scene=q,arm=a,rep=j,trial=index,position=i,
                 width=160 if a in ("go","low")else 640,load_s=loading,track_s=t["track_s"],
                 ready_s=t["ready_s"],map_s=t["map_s"],**x,**info))
        print(mode,a,j,s,round(info["process_s"],5),info["foreign"],info["unknown"])
        atomic(capture,records)
        return records
    entries=[]
    index=0
    for j in range(4):
        order=TUM[j:]+TUM[:j]
        for a in BLOCK[j:]+BLOCK[:j]:
            entries.extend(one("bulk",a,j,order,index))
            index+=1
    for j in range(3):
        for i in range(len(TUM)):
            s=TUM[(j+i)%len(TUM)]
            for a in (SINGLE if (j+i)%2 else SINGLE[::-1]):
                entries.extend(one("solo",a,j,(s,),index))
                index+=1
    nv.nvmlShutdown()
    save("session_time",entries)


def readback(s):
    from experiments import v4_read
    from experiments.v4_controls import save
    from experiments.v4_sources import read
    from splatgain.v5_wire import decode
    from unittest.mock import patch
    fields=[]
    for row in read(ROOT/"results/session_time.csv"):
        if row["scene"]!=s:
            continue
        name="_".join(row[k]for k in ("mode","arm","rep"))
        fields.append((name,output(row["mode"],row["arm"],row["rep"],s,int(row["position"])),row["map_id"]))
    assert len(fields)==len(set(x[0]for x in fields))==22
    with patch.object(v4_read,"unpack",decode):
        table=v4_read.evaluate(s,fields,STORE/"views"/s,"symmetric")
    save("session_"+s,table)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        from experiments.v4_queue import run
        from experiments.v4_controls import save
        from experiments.v4_sources import read
        tasks={"time":(set(),"v7_service_clock",["time"],["results/session_time.csv"])}
        tasks.update({s:({"time"},"v7_service_clock",["read",s],[f"results/session_{s}.csv"])for s in TUM})
        run("session",tasks,4)
        save("session_maps",[q for s in TUM for q in read(ROOT/"results"/("session_"+s+".csv"))])
    elif sys.argv[1]=="external":
        external(int(sys.argv[2]),sys.argv[3]if len(sys.argv)>3 else None)
    elif sys.argv[1]=="time":
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            measure()
    else:
        readback(sys.argv[2])
