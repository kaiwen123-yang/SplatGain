"""Resident network: no reuse of frame features, trajectories, packets, maps or outputs."""
import os
import sys
import time
import json
from pathlib import Path
import subprocess
import fcntl
from experiments.v5_clock import HERE,FRONT,SEED,WEIGHTS

EARLY="--prefetch" in sys.argv
if EARLY:
    sys.argv.remove("--prefetch")
TAG="prefetch" if EARLY else "resident"
OUT=HERE/TAG
ROUTE=os.environ.get("SG_STREAM_MODEL","v5")
assert ROUTE in ("v5","route")


def build():
    import torch
    import numpy as np
    from experiments.v4_sources import TUM,preload,read,sha
    from experiments.v3ad_sensor import source_folder
    from splatgain.v3aq_input import ingest
    from experiments.v4_clock import TRACK,verify_fine
    from experiments import v4_clock
    from experiments.v5_packets import build as proposals,observe_input
    from experiments.v5_witness import observe
    from experiments.v5_delivery import predict
    from splatgain.v5_wire import encode
    from splatgain.v3x_compact import unpack
    from splatgain.v5_compete import WitnessUpdate
    from experiments.v4_controls import save
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import patch
    import hashlib
    import resource
    import pynvml as nv
    import psutil
    from threading import Thread, Event

    torch.set_num_threads(1)
    preload()
    nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByIndex(0)
    weights=WEIGHTS
    if ROUTE=="route":
        from splatgain.v6_route import RouteUpdate
        from splatgain.v6_budget import extension,evidence
        from experiments.v6_data import observations,ridge
        from experiments.v4_queue import sha
        weights=HERE/"route/model/route_11/net.pt"
        assert sha(weights)==json.loads((weights.parent/"receipt.json").read_text())["weights"]
        extension()
        net=RouteUpdate()
    else:
        net=WitnessUpdate("joint")
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True,mmap=True))
    net=net.eval().cuda()
    torch.cuda.synchronize()
    rows=[]
    pool=ThreadPoolExecutor(1)
    for rep in range(4):
        for j in range(4):
            s=TUM[(j+rep)%4]
            d=OUT/str(rep)/s
            d.mkdir(parents=True,exist_ok=False)
            src=d/"tracker/mav0"
            register=[FRONT,"--input",source_folder(s,4),"--out",d/"tracker","--stride","4",
                  "--method","orb","--features","512","--threads","20","--refit","direct","--alignment","symmetric"]
            cmd=[SEED,"--input",src,"--out",d/"seed.sg16","--stride","4","--steps","3",
                 "--visibility","6,1,12,1,1.25,2,3","--consensus","3,2,0.40"]
            seen=[]
            done=Event()
            proc=psutil.Process()
            def meter():
                while not done.is_set():
                    try:
                        tasks=[proc,*proc.children(recursive=True)]
                        ids={a.pid for a in tasks}
                        current=nv.nvmlDeviceGetComputeRunningProcesses(gpu)
                        seen.append((sum(x.usedGpuMemory for x in current if x.pid in ids),
                            sum(1 for x in current if x.pid not in ids),sum(x.memory_info().rss for x in tasks)))
                    except psutil.NoSuchProcess:
                        pass
                    done.wait(.01)
            def cpu():
                return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
            sampler=Thread(target=meter,daemon=True)
            sampler.start()
            prev=cpu()
            start=time.monotonic()
            subprocess.run(register,env=dict(os.environ,OMP_NUM_THREADS="20",OMP_WAIT_POLICY="PASSIVE"),
                           stdout=(d/"track.log").open("xb"),check=True)
            track=time.monotonic()
            future=pool.submit(subprocess.check_output,cmd)
            (_,_,T,_),info=ingest(src)
            frame=np.memmap(src/"fine.bin",offset=24,mode="r",dtype=[("rgb","u1",(480,640,3)),("z","<u2",(480,640))])
            assert len(frame)==len(T)
            c,z=frame["rgb"],frame["z"]
            pending=observe_input(c,z) if EARLY else None
            if ROUTE=="route":
                assert EARLY
                depth,rgb,centres,value=pending
                extra=[ridge(depth[i:i+8],centres[i:i+8,:,0])for i in range(0,len(T),8)]
                add,score=(torch.cat(v)for v in zip(*extra))
                pending=(depth,rgb,torch.cat([centres,add],1),torch.cat([value,score],1))
                del extra,add,score,centres,value
            seed=json.loads(future.result())
            g=unpack((d/"seed.sg16").read_bytes())
            seed_done=time.monotonic()
            K=[525.,525.,319.5,239.5]
            with torch.inference_mode():
                b=proposals(c,z,K,T,g,resident=True,prepared=pending)
                del pending
                if ROUTE=="route":
                    b.update(observations(b,rgb,depth,K,T))
                    del rgb,depth
                    b["credit"]=evidence(b["field"],z,K,T)
                b["witness"]=observe(b,c,z,K,T,resident=True)
                out,x,_,_=predict(b,net,"on")
                n=len(g)
                kept=out[n:,10]*255>.5
                field=torch.cat([out[:n],out[n:][kept]],0).cpu().numpy()
                del b,out,x,kept
            path=d/"field.sgx"
            path.write_bytes(encode(field))
            if EARLY:
                torch.cuda.empty_cache()
            end=time.monotonic()
            cost=cpu()-prev
            done.set()
            sampler.join()
            del c,z,frame
            ref,=read(TRACK/"external"/s/"chain.csv")
            assert sha(d/"tracker/registration.csv")==ref["raw_path_sha"]
            assert info["sensor"]==seed["sensor"]==ref["sensor"]
            assert info["camera"]==seed["camera_csv"]==ref["camera"]
            assert info["writes"]==int(ref["writes"])
            with (src/"fine.bin").open("rb") as f:
                f.read(24)
                digest=hashlib.file_digest(f,"sha256").hexdigest()
            with patch.object(v4_clock,"ROOT",Path(os.environ["SG_V4"])):
                verify_fine(s,src/"fine.bin",dict(writes=len(T),detail=3,fine_data=digest))
            own,others,rss=zip(*seen)
            rows.append(dict(scene=s,rep=rep,process_s=end-start,track_s=track-start,seed_s=seed_done-track,
                      update_s=end-seed_done,cpu_s=cost,peak_mib=max(own)/2**20,rss_bytes=max(rss),
                      concurrent=int(max(others)>0),writes=len(T),sensor=info["sensor"],camera=info["camera"],
                      map_id=sha(path),points=len(field),size=path.stat().st_size))
            if ROUTE=="route":
                rows[-1]["model"]=sha(weights)
            print(s,rep,round(end-start,4),max(own)/2**20)
    pool.shutdown()
    nv.nvmlShutdown()
    save(TAG,rows)


def score(s):
    from experiments.v4_sources import read
    from experiments import v4_read
    from experiments.v4_controls import save
    from splatgain.v5_wire import decode
    from unittest.mock import patch
    series=[q for q in read(HERE/"results"/(TAG+".csv"))if q["scene"]==s]
    assert len(series)==4
    with patch.object(v4_read,"unpack",decode):
        rows=v4_read.evaluate(s,[(q["rep"],OUT/q["rep"]/s/"field.sgx",q["map_id"])for q in series],OUT/"views"/s,"symmetric")
    save(("fast_" if EARLY else "warm_")+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["build"]:
        with (HERE/"log/meter.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            build()
    elif sys.argv[1:]:
        score(sys.argv[1])
    else:
        from experiments.v4_queue import run
        from experiments.v4_sources import TUM,read
        from experiments.v4_controls import save
        flag=["--prefetch"] if EARLY else []
        readout="fast" if EARLY else "warm"
        jobs={"build":(set(),"v5_resident",["build",*flag],["results/"+TAG+".csv"])}
        for s in TUM:
            jobs[s]=({"build"},"v5_resident",[s,*flag],["results/"+readout+"_"+s+".csv"])
        run(TAG,jobs,4)
        save(readout,[q for s in TUM for q in read(HERE/"results"/(readout+"_"+s+".csv"))])
