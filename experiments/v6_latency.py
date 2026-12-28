"""Direct twice, resident model. Do not charge scores to mapping or reuse packets."""
import json
import os
import sys
import subprocess
import time
import fcntl
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from experiments.v4_queue import ROOT,sha,run
from experiments.v4_sources import TUM,read
from experiments.v4_controls import save
from experiments.v5_clock import FRONT,SEED,V4

OUT=ROOT/"twice"


def build():
    import hashlib
    import numpy as np
    import torch
    import resource
    import pynvml as nv
    from experiments.v3ad_sensor import source_folder
    from experiments.v4_sources import preload
    from experiments import v4_clock as prior,v5_packets as packets
    from experiments.v5_delivery import predict
    from experiments.v6_data import prepare
    from splatgain.v3aq_input import ingest
    from splatgain.v3x_compact import unpack
    from splatgain.v5_wire import encode,decode
    from splatgain.v6_budget import extension,evidence,decide
    from splatgain.v6_section import sample,restrict
    from splatgain.v6_relation import RelationUpdate
    torch.set_num_threads(1)
    preload()
    extension()
    model=ROOT/"model/aligned_11/net.pt"
    h=sha(model)
    assert json.loads((model.parent/"receipt.json").read_text())["weights"]==h
    net=RelationUpdate()
    net.load_state_dict(torch.load(model,map_location="cpu",weights_only=True,mmap=True))
    net=net.cuda().eval()
    torch.cuda.synchronize()
    nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByIndex(0)
    def other():
        return sum(p.pid!=os.getpid() for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu))
    def cpu():
        return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
    results=[]
    with ThreadPoolExecutor(1)as pool,torch.inference_mode():
        for j in range(4):
            for l in range(4):
                s=TUM[(j+l)%4]
                d=OUT/str(j)/s
                d.mkdir(parents=True,exist_ok=False)
                src=d/"tracker/mav0"
                front=[FRONT,"--input",source_folder(s,4),"--out",d/"tracker","--stride","4",
                       "--method","orb","--features","512","--threads","20","--refit","direct","--alignment","symmetric"]
                cmd=[SEED,"--input",src,"--out",d/"seed.sg16","--stride","4","--steps","3",
                     "--visibility","6,1,12,1,1.25,2,3","--consensus","3,2,0.40"]
                torch.cuda.reset_peak_memory_stats()
                concurrent=other()
                before=cpu()
                start=time.monotonic()
                subprocess.run(front,env=dict(os.environ,OMP_NUM_THREADS="20",OMP_WAIT_POLICY="PASSIVE"),
                               stdout=(d/"track.log").open("xb"),check=True)
                track=time.monotonic()
                future=pool.submit(subprocess.check_output,cmd)
                (_,_,T,_),info=ingest(src)
                data=np.memmap(src/"fine.bin",offset=24,mode="r",dtype=[("rgb","u1",(480,640,3)),("z","<u2",(480,640))])
                assert len(data)==len(T)
                c,z=data["rgb"],data["z"]
                k=[525.,525.,319.5,239.5]
                # Start camera-only work before the analytic field becomes available.
                prepared=packets.observe_input(c,z)
                extra,flanks=sample(c,z,k,T,confirm=2)
                init=json.loads(future.result())
                raw=unpack((d/"seed.sg16").read_bytes())
                initialized=time.monotonic()
                # No reuse across runs. The prepared tuple belongs to these exact input arrays.
                with patch.object(packets,"observe_input",lambda a,b:prepared):
                    b=prepare(c,z,k,T,raw)
                del prepared
                g=b["field"]
                f,*_=predict(b,net,"on")
                n=len(g)
                active=torch.cat([f[:n],f[n:][f[n:,10]*255>.5]],0).contiguous()
                torch.cuda.synchronize()
                proposed=time.monotonic()
                src_support=evidence(g,z,k,T)
                dst_support=evidence(active,z,k,T)
                out=decide(g,active,src_support,dst_support,"safe")
                keep=torch.cat([out[:n],out[n:][out[n:,10]*255>.5]])
                x=torch.tensor(decode(encode(keep.cpu().numpy())),device="cuda")
                supported=time.monotonic()
                pressure=evidence(x,flanks,k,T)
                field=torch.cat([restrict(x,pressure,1.3),extra]).cpu().numpy()
                path=d/"field.sgx"
                path.write_bytes(encode(field))
                end=time.monotonic()
                cost=cpu()-before
                peak=torch.cuda.max_memory_allocated()
                concurrent=max(concurrent,other())
                del data,c,z,b,g,f,active,src_support,dst_support,keep,x,out,pressure,extra,_
                ref,=read(prior.TRACK/"external"/s/"chain.csv")
                assert sha(d/"tracker/registration.csv")==ref["raw_path_sha"]
                assert info["sensor"]==init["sensor"]==ref["sensor"]
                assert info["camera"]==init["camera_csv"]==ref["camera"] and info["writes"]==int(ref["writes"])
                with (src/"fine.bin").open("rb")as stream:
                    stream.read(24)
                    digest=hashlib.file_digest(stream,"sha256").hexdigest()
                with patch.object(prior,"ROOT",V4):
                    prior.verify_fine(s,src/"fine.bin",dict(writes=len(T),detail=3,fine_data=digest))
                results.append(dict(scene=s,rep=j,process_s=end-start,track_s=track-start,
                           init_s=initialized-track,proposal_s=proposed-initialized,
                           support_s=supported-proposed,finish_s=end-supported,cpu_s=cost,
                           other_at_boundary=concurrent,torch_peak_bytes=peak,writes=len(T),sensor=info["sensor"],
                           camera=info["camera"],model=h,map_id=sha(path),points=len(field),size=path.stat().st_size))
                print(s,j,round(end-start,5))
    nv.nvmlShutdown()
    save("twice_time",results)


def score(s):
    from experiments import v4_read
    from splatgain.v5_wire import decode
    entries=[q for q in read(ROOT/"results/twice_time.csv") if q["scene"]==s]
    assert len(entries)==4
    files=[(q["rep"],OUT/q["rep"]/s/"field.sgx",q["map_id"])for q in entries]
    with patch.object(v4_read,"unpack",decode):
        rows=v4_read.evaluate(s,files,OUT/"views"/s,"symmetric")
    save("twice_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["build"]:
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            build()
    elif sys.argv[1:]:
        score(sys.argv[1])
    else:
        jobs={"build":(set(),"v6_latency",["build"],["results/twice_time.csv"])}
        jobs.update({s:({"build"},"v6_latency",[s],["results/twice_"+s+".csv"])for s in TUM})
        run("latency",jobs,4)
        save("twice_quality",[q for s in TUM for q in read(ROOT/"results"/("twice_"+s+".csv"))])
