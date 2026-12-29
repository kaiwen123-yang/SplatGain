"""Raw camera tracking to sealed map, using registration matches once. No map cache."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import ctypes
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from threading import Thread,Event
import time
import resource
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from experiments.v7_map import ROOT,TUM,emit,read,setup,sha,run,BANK
from experiments.v7_profile import mapper,build_seed,get_signals
from experiments.v7_layered import propose,make,response
from experiments.v7_anchor import restore
from experiments.v3ad_sensor import source_folder
from splatgain.v7_observe import packet
from splatgain.v7_marginal import accumulate
from splatgain.v6_budget import evidence
from splatgain.v6_section import sample,restrict
from splatgain.v7_rim import details
from splatgain.v5_wire import encode,decode

FRONT=ROOT/"native/track"
STORE=ROOT/"speed"


def register(d,folder,threads=20):
    cmd=[FRONT,"--input",folder,"--out",d/"tracker","--stride","4","--method","orb","--features","512",
         "--threads",str(threads),"--refit","direct","--alignment","symmetric"]
    with (d/"tracking.log").open("xb")as log:
        subprocess.run(cmd,env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_WAIT_POLICY="PASSIVE"),
                       stdout=log,check=True)
    return d/"tracker/mav0"


def read_stream(src):
    r=read(src/"gt_trajectory.csv")
    T=np.tile(np.eye(4),(len(r),1,1))
    T[:,:3,3]=[[float(q["p"+v])for v in "xyz"]for q in r]
    T[:,:3,:3]=Rotation.from_quat([[float(q["q"+v])for v in "xyzw"]for q in r]).as_matrix()
    dtype=[("rgb","u1",(480,640,3)),("z","<u2",(480,640))]
    raw=np.memmap(src/"fine.bin",offset=24,mode="r",dtype=dtype)
    assert len(r)==len(raw)>=7
    c,z=raw["rgb"],raw["z"]
    k=[525.,525.,319.5,239.5]
    e=np.fromfile(src/"links.f64",dtype="<f8").reshape(-1,19)
    assert np.isfinite(e).all()
    return c,z,k,T,e


def prepare(c,z):
    # One transfer for all passes, original range mask.
    d=torch.from_numpy(np.array(z,dtype="<u2",copy=True)).cuda().float()
    d=torch.where((d>=1500)&(d<=40000),d/5000.,0.)
    color=torch.from_numpy(np.ascontiguousarray(c)).cuda()
    return d,color


def detail(c,z,k,T,pair,cap):
    extra,flanks=sample(c,z,k,T,confirm=2,prepared=pair)
    if cap==0:
        return extra,flanks
    add,info,mask=details(c,z,k,T,cap=cap,voxel=1.8,prepared=pair)
    support,_,free,__,span,color,count=info.unbind(1)
    vote=(mask[:,0]>0)&(support>=3)&(free==0)&(span>.02)&(color<.12)
    return torch.cat([extra,add[vote]]),flanks


def build(b,raw,c,z,k,T,pair,extra,flanks,*,rate=1,batch=8,level=.665,boost=.05):
    n=len(b["g"])
    g,a,owner=make(b,raw["field"])
    s=accumulate(g,a,owner,n,c,z,k,T,rate=rate,prepared=pair,batch=batch)
    gain=b["g"][:,10]
    proposal=(gain+.40*gain*(1-gain)).contiguous()
    idx=torch.full((n,),-1,dtype=torch.int32,device="cuda")
    stats=accumulate(b["g"],proposal,idx,n,c,z,k,T,rate=rate,prepared=pair,batch=batch)
    p=response(g,a,n,s,stats,level=level,boost=boost)
    observed=evidence(p,flanks,k,T)
    return torch.cat([restrict(p,observed,1.3),extra])


def cpu():
    return time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


@contextmanager
def meter():
    import pynvml as nv
    import psutil
    nv.nvmlInit()
    card=nv.nvmlDeviceGetHandleByIndex(0)
    proc=psutil.Process()
    def sample_memory():
        try:
            own=[proc,*proc.children(recursive=True)]
            pids={p.pid for p in own}
            tasks=nv.nvmlDeviceGetComputeRunningProcesses(card)
            samples.append((sum(p.usedGpuMemory for p in tasks if p.pid in pids)/2**20,
                           int(any(p.pid not in pids for p in tasks)),sum(p.memory_info().rss for p in own)))
        except psutil.NoSuchProcess:
            pass
    done=Event()
    samples=[]
    def loop():
        while not done.is_set():
            sample_memory()
            done.wait(.01)
    t=Thread(target=loop,daemon=True)
    t.start()
    try:
        yield samples
    finally:
        done.set()
        t.join()
        nv.nvmlShutdown()


def verify(s,d):
    from splatgain.v3aq_input import ingest
    (_,_,T,_),info=ingest(d/"tracker/mav0")
    old=json.loads((BANK/s/"mapper.json").read_text())
    assert info["sensor"]==old["sensor"] and info["camera"]==old["camera_csv"]
    assert np.array_equal(read_stream(d/"tracker/mav0")[3],T)
    frozen=BANK/s/"fine.bin"
    with frozen.open("rb")as a,(d/"tracker/mav0/fine.bin").open("rb")as b:
        assert a.read(24)==b.read(24)
        for i in range(len(T)):
            assert a.read(921600)==b.read(921600)
            z=np.frombuffer(b.read(614400),"<u2").copy()
            z[(z<1500)|(z>40000)]=0
            assert a.read(614400)==z.tobytes()
        assert not a.read(1) and not b.read(1)
    return info


@torch.inference_mode()
def trial(s,tag,j,net,fn,pool,model_hash):
    d=STORE/tag/str(j)/s
    d.mkdir(exist_ok=False,parents=True)
    torch.cuda.synchronize()
    with meter()as memory:
        cpu0=cpu()
        tic=time.monotonic()
        src=register(d,source_folder(s,4))
        start=time.monotonic()
        k=[525.,525.,319.5,239.5]
        bg=pool.submit(build_seed,fn,src,d/"seed.sg16",k)
        c,z,k,T,e=read_stream(src)
        pose=pool.submit(get_signals,T,e,np.zeros((len(T),11)))
        pair=prepare(c,z)
        cap=2500 if tag=="links" else 1152
        extra,flank=detail(c,z,k,T,pair,cap)
        g=bg.result()
        joined=time.monotonic()
        b=packet(c,z,k,T,g,prepared=pair,batch=10,strict=True)
        b["signals"]=torch.tensor(pose.result(),device="cuda")
        out=propose(net,b,"live")
        torch.cuda.synchronize()
        learned=time.monotonic()
        geometry=build(b,out,c,z,k,T,pair,extra,flank,rate=1 if tag=="links"else 4)
        f=d/"field.sgx"
        f.write_bytes(encode(geometry.cpu().numpy()))
        end=time.monotonic()
        spent=cpu()-cpu0
    info=verify(s,d)
    peak,other,rss=map(max,zip(*memory))
    record=dict(scene=s,arm=tag,rep=j,process_s=end-tic,track_s=start-tic,initial_s=joined-start,
                network_s=learned-joined,finish_s=end-learned,cpu_s=spent,
                peak_mib=peak,concurrent=other,rss=rss,weights=model_hash,front=sha(FRONT),map_id=sha(f),
                writes=len(T),links=len(e),points=len(geometry),size=f.stat().st_size,sensor=info["sensor"],camera=info["camera"])
    print(s,tag,j,round(end-tic,5),peak)
    return record


def bench():
    setup()
    model,h=restore("joint",11)
    fn=mapper()
    rows=[]
    with ThreadPoolExecutor(2)as pool:
        for j in range(4):
            for i in range(4):
                s=TUM[(i+j)%4]
                for tag in (("links","light") if (i+j)%2==0 else ("light","links")):
                    rows.append(trial(s,tag,j,model,fn,pool,h))
    emit.save("resident",rows)


def score(s):
    from unittest.mock import patch
    from experiments import v4_read
    base=ROOT/"profile"/s/"field.sgx"
    entries=[q for q in read(ROOT/"results/resident.csv")if q["scene"]==s]
    assert len(entries)==8
    fields=[("serial",base,sha(base))]+[(q["arm"]+"_"+q["rep"],STORE/q["arm"]/q["rep"]/s/"field.sgx",q["map_id"])for q in entries]
    with patch.object(v4_read,"unpack",decode):
        rows=v4_read.evaluate(s,fields,STORE/"views"/s,"symmetric")
    emit.save("speed_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["bench"]:
        with (ROOT/"log/meter.lock").open("a")as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            bench()
    elif sys.argv[1:]:
        score(sys.argv[1])
    else:
        jobs={"bench":(set(),"v7_fast",["bench"],["results/resident.csv"])}
        jobs.update({s:({"bench"},"v7_fast",[s],["results/speed_"+s+".csv"])for s in TUM})
        run("resident",jobs,4)
        emit.save("speed",[q for s in TUM for q in read(ROOT/"results"/("speed_"+s+".csv"))])
