"""Interleave native fresh processes. Keep co-tenancy, startup and rendering explicit."""
import os
from pathlib import Path
import re
import sys
import site
import csv
import time
import json
import hashlib
import resource
import subprocess as sp

import psutil
from experiments.v3h_stream_report import read, publish
from experiments.v3l_external import BINARY, digest

BASE = Path(os.environ["BASE"])
SMOOTH = BASE/"smooth"
BENCH = BASE/"bench"/os.environ.get("SG_TRIAL","shared")
ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT/"results/v3x"
SCENES = ("1_desk","1_desk2","1_xyz","1_room")
ARMS = ("anchor","fusion","raw","once","photo","attention","go")
REPEAT = 3


def snapshot():
    buf = sp.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],
                          text=True)
    return {int(p):int(v) for p,v in csv.reader(buf.splitlines()) if p.strip().isdigit() and v.strip().isdigit()}


def command(s,a,dest):
    if a!="go":
        return [sys.executable,"-Bu",os.environ["RENDER"],"experiments.v3x_clock_worker",s,a,dest],ROOT,os.environ.copy()
    root = Path(os.environ["GOENV"]).resolve()
    app = root/"equal/okvis2x_app_synchronous"
    assert digest(app)==BINARY
    syslib = Path(site.getsitepackages()[0])
    paths = [root/"portable",root/"lib",Path("/usr/local/cuda/lib64"),syslib/"torch/lib",
             syslib/"nvidia/cudnn/lib",syslib/"nvidia/cusparselt/lib",syslib/"nvidia/nccl/lib"]
    env = dict(os.environ,LD_LIBRARY_PATH=":".join(map(str,paths))+":"+os.getenv("LD_LIBRARY_PATH",""),
               OMP_NUM_THREADS="2",GLOG_logtostderr="1",OPENCV_LOG_LEVEL="ERROR")
    source = SMOOTH/"external"/s
    folder = dest/"goRun"
    folder.mkdir(exist_ok=False)
    return [app,"--gt-poses","--headless",source/"config/okvis2.yaml",source/"config/se2.yaml",
            source/"mav0",folder],folder,env


def external(s,dest):
    before, = read(SMOOTH/"external"/s/"verified.csv")
    path = dest/"goRun"
    msg = (dest/"stdout.log").read_text(errors="replace")
    pairs = [(int(i),int(j)) for i,j in re.findall("SG8 RETURN ([0-9]+) ([0-9]+)",msg)]
    stamps = [int(x["#timestamp [ns]"]) for x in read(SMOOTH/f"external/{s}/mav0/rgb0/data.csv")]
    if (pairs != [(t,t) for t in stamps] or len(pairs)!=int(before["writes"]) or
        "GS integration failed" in msg or "20/20" not in msg or "Processing complete." not in msg):
        raise ValueError("external application did not consume the exact schedule")
    summary, = read(next(path.glob("*run_summary.csv")))
    cloud = path/f"gs/merged/iteration_{len(stamps)}/point_cloud.ply"
    points = int(summary["final_global_gaussian_count"])
    sha = digest(cloud)
    hdr = dict(before,sha=sha,points=points,keyframes=int(summary["keyframes"]))
    publish(dest,"verified",[hdr])
    return dict(sensor=hdr["sensor"],track=hdr["track"],writes=len(stamps),points=points,
                output_bytes=cloud.stat().st_size,map_id=sha,load_s="",compute_s="",publish_s="",
                prepared_s=float(summary["total_processing_time_sec"]),peak_allocated="")


def trial(s,a,rep,order):
    dest = BENCH/f"r{rep}"/s/a
    final = dest/"clock.json"
    if final.is_file():
        record = json.loads(final.read_text())
        assert (record["scene"],record["arm"],record["round"],record["order"])==(s,a,rep,order)
        return record
    dest.mkdir(parents=True,exist_ok=True)
    ref, = read(SMOOTH/"external"/s/"verified.csv")
    cmd,cwd,env = command(s,a,dest)
    prior = snapshot()
    others, peaks, host = [sum(prior.values())],[],[]
    programs = [len(prior)]
    prev = resource.getrusage(resource.RUSAGE_CHILDREN)
    with (dest/"stdout.log").open("xb") as f:
        start = time.perf_counter()
        child = sp.Popen(cmd,cwd=cwd,env=env,stdout=f,stderr=sp.STDOUT)
        proc = psutil.Process(child.pid)
        while child.poll() is None:
            try:
                host.append(proc.memory_info().rss)
            except psutil.NoSuchProcess:
                pass
            now = snapshot()
            peaks.append(now.pop(child.pid,0))
            others.append(sum(now.values()))
            programs.append(len(now))
            try:
                child.wait(timeout=.7)
            except sp.TimeoutExpired:
                pass
        end = time.perf_counter()
    if child.returncode:
        raise RuntimeError((s,a,rep,"failed worker",child.returncode))
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    data = external(s,dest) if a=="go" else json.loads((dest/"measurement.json").read_text())
    assert all(str(data[k])==ref[k] for k in ("writes","sensor","track"))
    # CPU-seconds include light monitoring commands, which is why this is marked as a proxy.
    result = dict(scene=s,arm=a,round=rep,order=order,**data,process_s=end-start,
          cpu_proxy_s=usage.ru_utime+usage.ru_stime-prev.ru_utime-prev.ru_stime,
          gpu_samples=len(peaks),own_sampled_MiB=max(peaks,default=0),rss_sampled_bytes=max(host,default=0),
          other_min_MiB=min(others),other_peak_MiB=max(others),other_contexts=max(programs))
    final.write_text(json.dumps(result))
    print(s,a,rep,round(result["prepared_s"],3),round(result["process_s"],3),max(others),flush=True)
    return result


def bench():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    rows = []
    for r in range(REPEAT):
        for j in range(len(SCENES)):
            s = SCENES[(j+r)%len(SCENES)]
            seq = ARMS if r%2==0 else ARMS[::-1]
            k = (j+2*r)%len(seq)
            for a in seq[k:]+seq[:k]:
                rows.append(trial(s,a,r,len(rows)))
    assert len(rows)==len(SCENES)*len(ARMS)*REPEAT
    publish(PUB,"clock_"+BENCH.name,rows)


if __name__=="__main__":
    bench()
