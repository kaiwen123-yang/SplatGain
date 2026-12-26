"""Matched, cold-process timing. No CUDA context in this controller. Score in a later process."""
from pathlib import Path
import subprocess as sp
import os
import sys
import json
import resource
import time
from threading import Thread,Event
import psutil

from experiments.v3x_clock import BASE,SMOOTH,SCENES,REPEAT,command,external,digest,publish,read

PUB = Path(__file__).resolve().parents[1]/"results/v3ab"
BINARY = BASE/"native/sgmap"
NATIVE = {"native4once":("once4",4,1),"native4":("photo4",4,3),
          "native3":("photo3",3,3),"native5":("photo5",5,3)}
ARMS = ("native4once","go","native3","python4once","native4","fusion","native5")
DEST = BASE/"native"/os.getenv("SG_TRIAL","timed")


def request(s,arm,d):
    if arm in NATIVE:
        _,stride,steps = NATIVE[arm]
        return [BINARY,"--input",SMOOTH/f"external/{s}/mav0","--out",d/"field.sg16",
                "--stride",str(stride),"--steps",str(steps)],d,os.environ.copy()
    if arm=="python4once":
        cfg,cwd,env = command(s,"once4",d)
        assert cfg[3]=="experiments.v3x_clock_worker"
        cfg[3] = "experiments.v3z_cost_worker"
        return cfg,cwd,env
    return command(s,arm,d)


def measure(s,a,rep,order,nv,device):
    d = DEST/f"r{rep}"/s/a
    final = d/"clock.json"
    if final.exists():
        rec = json.loads(final.read_text())
        assert (rec["scene"],rec["arm"],rec["round"],rec["order"])==(s,a,rep,order)
        if a in NATIVE:
            assert rec["native_build"]==digest(BINARY)
        return rec
    d.mkdir(exist_ok=True,parents=True)
    ref, = read(SMOOTH/f"external/{s}/verified.csv")
    cmd,cwd,env = request(s,a,d)
    samples = []
    error = []
    stop = Event()
    def watch(child):
        try:
            task = psutil.Process(child.pid)
            while not stop.is_set():
                now = nv.nvmlDeviceGetComputeRunningProcesses(device)
                own = sum(q.usedGpuMemory for q in now if q.pid==child.pid)
                co = [q.usedGpuMemory for q in now if q.pid!=child.pid]
                try:
                    rss = task.memory_info().rss
                except psutil.NoSuchProcess:
                    rss = 0
                samples.append((own,sum(co),len(co),rss))
                stop.wait(.01)
        except Exception as e:
            error.append(e)
    with (d/"stdout.log").open("xb") as out:
        prior = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter()
        child = sp.Popen(cmd,cwd=cwd,env=env,stdout=out,stderr=sp.STDOUT)
        observer = Thread(target=watch,args=(child,))
        observer.start()
        status = child.wait()
        end = time.perf_counter()
        stop.set()
        observer.join()
        current = resource.getrusage(resource.RUSAGE_CHILDREN)
    if status!=0 or error or not samples:
        raise RuntimeError((s,a,rep,status,str(error)))
    if a=="go":
        data = external(s,d)
    elif a in NATIVE:
        data = json.loads((d/"stdout.log").read_text())
        assert (data["stride"],data["steps"])==NATIVE[a][1:]
        assert data["camera_csv"]==digest(SMOOTH/f"external/{s}/mav0/gt_trajectory.csv")
        assert data["map_id"]==digest(d/"field.sg16")
        data["track"] = ref["track"]
    else:
        data = json.loads((d/"measurement.json").read_text())
    assert all(str(data[k])==ref[k] for k in ("writes","track","sensor"))
    selected = {k:data[k] for k in ("writes","sensor","track","map_id","points","output_bytes",
                                      "load_s","compute_s","publish_s","prepared_s","peak_allocated")}
    own,co,count,rss = zip(*samples)
    assert max(own)<2**40 and max(co)<2**40
    info = dict(scene=s,arm=a,round=rep,order=order,**selected,native_build=digest(BINARY) if a in NATIVE else "",
          geometry_s=data.get("geometry_s",""),colour_s=data.get("colour_s",""),process_s=end-start,
          cpu_s=current.ru_utime+current.ru_stime-prior.ru_utime-prior.ru_stime,
          gpu_samples=len(samples),own_sampled_MiB=max(own)/2**20,rss_sampled_bytes=max(rss),
          other_min_MiB=min(co)/2**20,other_peak_MiB=max(co)/2**20,other_contexts=max(count))
    tmp = d/"clock.tmp"
    tmp.write_text(json.dumps(info))
    tmp.replace(final)
    print(s,a,rep,round(info["process_s"],4),info["own_sampled_MiB"],info["other_peak_MiB"],flush=True)
    return info


def bench():
    import pynvml as nv
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    assert DEST.name in ("timed","repeated")
    assert sum(int(v["passes"]) for v in read(PUB/"parity_passA.csv"))==16
    nv.nvmlInit()
    device = nv.nvmlDeviceGetHandleByIndex(0)
    try:
        rows = []
        for r in range(REPEAT):
            for j in range(len(SCENES)):
                s = SCENES[(j+r)%len(SCENES)]
                seq = ARMS if r%2==0 else ARMS[::-1]
                k = (j+2*r)%len(seq)
                for a in seq[k:]+seq[:k]:
                    rows.append(measure(s,a,r,len(rows),nv,device))
        assert len(rows)==84
        publish(PUB,DEST.name,rows)
    finally:
        nv.nvmlShutdown()


if __name__=="__main__":
    bench()
