"""Cold process per four-sequence block. Both pipelines may overlap the following tracker."""
import sys
import json
import os
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path
import site
import fcntl
import resource

ROOT=Path(os.environ["SG_RUN"])
BASE=Path(os.environ["BASE"])
V3=Path(os.environ["SG_V3"])
OUT=ROOT/"cycle"
TUM=("1_desk","1_desk2","1_xyz","1_room")
TAGS=("go","links","light")


def front(d,scene,ref):
    inp=BASE/("run/data" if scene=="1_desk" else "faster/even")/("rgbd_dataset_freiburg"+scene)
    track=V3/"symmetric/native/sgtrack" if ref else ROOT/"native/track"
    d.mkdir(parents=True,exist_ok=False)
    t=time.monotonic()
    with (d/"front.log").open("xb")as f:
        sp.run([track,"--input",inp,"--out",d/"tracker","--stride","4","--method","orb","--features","512",
                "--threads","20","--refit","direct","--alignment","symmetric"],cwd=d,
                env=dict(os.environ,OMP_NUM_THREADS="20",OMP_WAIT_POLICY="PASSIVE"),stdout=f,check=True)
    return time.monotonic()-t


def go(scene,d,src):
    root=Path(os.environ["GOENV"]).resolve()
    lib=Path(site.getsitepackages()[0])
    paths=[root/"portable",root/"lib",Path("/usr/local/cuda/lib64"),lib/"torch/lib",
           lib/"nvidia/cudnn/lib",lib/"nvidia/cusparselt/lib",lib/"nvidia/nccl/lib"]
    env=dict(os.environ,LD_LIBRARY_PATH=":".join(map(str,paths))+":"+os.getenv("LD_LIBRARY_PATH",""),
             OMP_NUM_THREADS="2",GLOG_logtostderr="1",OPENCV_LOG_LEVEL="ERROR")
    config=BASE/"gopanel/retain/external"/scene/"config"
    dest=d/"goRun"
    dest.mkdir()
    for chain in ("cam0","cam1"):
        (src/chain).symlink_to("rgb0",target_is_directory=True)
    cmd=[root/"equal/okvis2x_app_synchronous","--gt-poses","--headless",config/"okvis2.yaml",config/"se2.yaml",src,dest]
    with (d/"stdout.log").open("xb")as f:
        sp.run(cmd,cwd=dest,env=env,stdout=f,stderr=sp.STDOUT,check=True)


def worker(tag,j):
    # Start the CPU stage before importing the learning runtime. New map for each scene.
    folder=OUT/str(j)/tag
    order=TUM[j:]+TUM[:j]
    times=[]
    start=time.monotonic()
    with ThreadPoolExecutor(1)as tracker,ThreadPoolExecutor(2)as pool:
        queue=[tracker.submit(front,folder/s,s,tag=="go")for s in order]
        if tag!="go":
            import numpy as np
            import torch
            from experiments.v7_fast import (setup,mapper,read_stream,restore,prepare,get_signals,packet,propose,
                                             detail,build_seed,build,encode)
            from splatgain.v7_color import refit,rgb_delta
            import cv2
            cv2.setNumThreads(1)
            setup()
            fn=mapper()
            model,h=restore("joint",11)
            torch.cuda.synchronize()
        prepared=time.monotonic()-start
        for s,job in zip(order,queue,strict=True):
            spent=job.result()
            dst=folder/s
            src=dst/"tracker/mav0"
            begin=time.monotonic()
            if tag=="go":
                go(s,dst,src)
            else:
                with torch.no_grad():
                    future=pool.submit(build_seed,fn,src,dst/"seed.sg16",[525.,525.,319.5,239.5])
                    c,z,k,T,e=read_stream(src)
                    knot=pool.submit(get_signals,T,e,np.zeros((len(T),11)))
                    pair=prepare(c,z)
                    extra,flank=detail(c,z,k,T,pair,2500 if tag=="links"else 1152)
                    g=future.result()
                    b=packet(c,z,k,T,g,prepared=pair,batch=10)
                    b["signals"]=torch.tensor(knot.result(),device="cuda")
                    out=propose(model,b,"live")
                    field=build(b,out,c,z,k,T,pair,extra,flank,rate=1 if tag=="links"else 4)
                    changes=refit(field,b["g"],c,z,k,T,step=5,prepared=pair)
                    field[:,11:]=(field[:,11:]+.8*rgb_delta(changes,2.)).clamp(0,1)
                    (dst/"field.sgx").write_bytes(encode(field.cpu().numpy()))
                    del b,field,c,z,T,e,out,pair,changes,g,future,knot,extra,flank
            stop=time.monotonic()
            times.append(dict(scene=s,track_s=spent,prepare_s=prepared,map_s=stop-begin,ready_s=stop-start))
    (folder/"time.json").write_text(json.dumps(times))


def artifact(d,tag):
    if tag!="go":
        return d/"field.sgx"
    f,=(d/"goRun/gs/merged").glob("*/point_cloud.ply")
    return f


def review(d,tag,s):
    from unittest.mock import patch
    from experiments import v3x_clock as clock
    from experiments.v4_clock import TRACK
    from experiments.v4_sources import read,sha
    from experiments.eth_audit import compare
    from splatgain.v3aq_input import ingest
    header,=read(TRACK/"external"/s/"chain.csv")
    src=d/"tracker/mav0"
    raw=json.loads((d/"front.log").read_text())
    assert raw["writes"]==raw["scheduled"]==int(header["writes"])
    assert sha(d/"tracker/registration.csv")==header["raw_path_sha"]
    if tag=="go":
        info=ingest(src)[1]
        with patch.object(clock,"SMOOTH",TRACK):
            rec=clock.external(s,d)
        assert "SG8 DROP"not in (d/"stdout.log").read_text(errors="replace")
        delta=compare(src/"gt_trajectory.csv",d/"goRun/gt_trajectory.csv-gs.csv")
        assert delta["rows"]==raw["writes"] and max(delta["max_m"],delta["max_rad"])<1.e-6
        summary,=read(next((d/"goRun").glob("*run_summary.csv")))
        assert raw["writes"]==int(summary["keyframes"])
        internal=float(summary["total_processing_time_sec"])
        points=rec["points"]
    else:
        from experiments.v7_fast import verify
        from splatgain.v5_wire import decode
        info=verify(s,d)
        internal=0.
        points=len(decode((d/"field.sgx").read_bytes()))
    assert info["sensor"]==header["sensor"] and info["camera"]==sha(TRACK/"external"/s/"mav0/gt_trajectory.csv")
    file=artifact(d,tag)
    return dict(sensor=info["sensor"],camera=info["camera"],writes=raw["writes"],points=points,inner_s=internal,
                map_id=sha(file),size=file.stat().st_size)


def timed(worker_module="v7_cycle",table="cold_batch"):
    import psutil
    import pynvml as nv
    from experiments.v4_queue import atomic,sha
    from experiments.v4_controls import save
    from experiments.v3af_clock import PARAMS,CONFIG
    from experiments.v3x_clock import BINARY
    assert sha(Path(os.environ["GOENV"])/"equal/okvis2x_app_synchronous")==BINARY
    assert all(sha(BASE/"gopanel/retain/external"/s/"config"/CONFIG)==PARAMS for s in TUM)
    nv.nvmlInit()
    device=nv.nvmlDeviceGetHandleByIndex(0)
    records=[]
    for j in range(3):
        for i in range(3):
            tag=TAGS[(j+i)%3]
            folder=OUT/str(j)/tag
            folder.mkdir(parents=True,exist_ok=True)
            dest=folder/"checked.json"
            if dest.exists():
                existing=json.loads(dest.read_text())
                assert all(r["map_id"]==sha(artifact(folder/r["scene"],tag))for r in existing)
                records+=existing
                continue
            samples=[]
            before=resource.getrusage(resource.RUSAGE_CHILDREN)
            with (folder/"child.log").open("xb")as log:
                start=time.monotonic()
                proc=sp.Popen([sys.executable,"-B","-m","experiments."+worker_module,"worker",tag,str(j)],stdout=log,stderr=sp.STDOUT)
                main=psutil.Process(proc.pid)
                while proc.poll() is None:
                    try:
                        tasks=[main,*main.children(recursive=True)]
                        ids={p.pid for p in tasks}
                        ctx=nv.nvmlDeviceGetComputeRunningProcesses(device)
                        samples.append((sum(t.usedGpuMemory for t in ctx if t.pid in ids)/2**20,
                           int(any(t.pid not in ids for t in ctx)),sum(p.memory_info().rss for p in tasks)))
                    except psutil.NoSuchProcess:
                        pass
                    time.sleep(.01)
                elapsed=time.monotonic()-start
            after=resource.getrusage(resource.RUSAGE_CHILDREN)
            assert proc.returncode==0 and samples,(tag,j,proc.returncode)
            cost=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
            peak,other,rss=map(max,zip(*samples))
            times=json.loads((folder/"time.json").read_text())
            assert [q["scene"]for q in times]==list(TUM[j:]+TUM[:j])
            result=[]
            for r in times:
                s=r["scene"]
                info=review(folder/s,tag,s)
                result.append(dict(arm=tag,rep=j,order=i,batch_s=elapsed,cpu_s=cost,peak_mib=peak,other=other,rss=rss,
                                  **r,**info))
            atomic(dest,result)
            records+=result
            print(tag,j,elapsed,peak,other,flush=True)
    nv.nvmlShutdown()
    save(table,records)


def evaluate(s,table="cold_batch",prefix="block_"):
    from unittest.mock import patch
    from experiments import v4_read
    from experiments.v4_controls import save
    from experiments.v4_sources import read
    from splatgain.v5_wire import decode
    rows=[q for q in read(ROOT/"results"/(table+".csv")) if q["scene"]==s]
    assert len(rows)==9
    fields=[(q["arm"]+"_"+q["rep"],artifact(OUT/q["rep"]/q["arm"]/s,q["arm"]),q["map_id"])for q in rows]
    with patch.object(v4_read,"unpack",decode):
        scores=v4_read.evaluate(s,fields,OUT/"views"/s,"symmetric")
    save(prefix+s,scores)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["time"]:
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            timed()
    elif sys.argv[1:]:
        if sys.argv[1]=="worker":
            worker(sys.argv[2],int(sys.argv[3]))
        else:
            evaluate(sys.argv[1])
    else:
        from experiments.v4_controls import save
        from experiments.v4_queue import run
        from experiments.v4_sources import read
        jobs={"time":(set(),"v7_cycle",["time"],["results/cold_batch.csv"])}
        jobs.update({s:({"time"},"v7_cycle",[s],["results/block_"+s+".csv"])for s in TUM})
        run("cycle",jobs,4)
        save("cold_maps",[r for s in TUM for r in read(ROOT/"results"/("block_"+s+".csv"))])
