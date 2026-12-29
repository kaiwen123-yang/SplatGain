"""Stage profile only. Recompute the first complete v7 anchored delivery from raw TUM."""
import ctypes
import json
import os
from pathlib import Path
import time
import subprocess
import cv2
import torch
import numpy as np
from experiments.v7_map import ROOT,TUM,sha,setup,emit,read,BANK
from experiments.v5_clock import FRONT
from experiments.v3ad_sensor import source_folder
from experiments.v7_flow import edges
from experiments.v7_anchor import restore
from experiments.v7_layered import propose,response,shared,decorate,make,accumulate
from splatgain.v7_register import reference,attenuate
from splatgain.v7_pose import graph,trust
from splatgain.v7_observe import packet
from splatgain.v3aq_input import ingest
from splatgain.v3x_compact import unpack
from splatgain.v5_wire import encode

LIB=ROOT/"native/seed.so"


def mapper():
    fn=ctypes.CDLL(str(LIB)).produce_seed
    fn.argtypes=[ctypes.c_char_p,ctypes.c_char_p]+[ctypes.c_float]*4
    fn.restype=ctypes.c_int
    return fn


def build_seed(fn,src,dest,k):
    code=fn(os.fsencode(src),os.fsencode(dest),k[0]/4,k[1]/4,(k[2]-1.)/4,(k[3]-1.)/4)
    if code:
        raise RuntimeError("native stage failed")
    return unpack(dest.read_bytes())


def register(s,d,folder=None,threads=20):
    path=source_folder(s,4) if folder is None else folder
    cmd=[FRONT,"--input",path,"--out",d/"tracker","--stride","4","--method","orb",
        "--features","512","--threads",str(threads),"--refit","direct","--alignment","symmetric"]
    with (d/"track.log").open("xb")as fp:
        subprocess.run(cmd,env=dict(os.environ,OMP_NUM_THREADS=str(threads),OMP_WAIT_POLICY="PASSIVE"),
                       stdout=fp,check=True)
    return d/"tracker/mav0"


def sensors(src):
    (_,_,T,_),info=ingest(src)
    dt=[("rgb","u1",(480,640,3)),("z","<u2",(480,640))]
    raw=np.memmap(src/"fine.bin",offset=24,mode="r",dtype=dt)
    assert len(raw)==len(T)==info["writes"]
    d=raw["z"].copy()
    d[(d<1500)|(d>40000)]=0
    return raw["rgb"],d,[525.,525.,319.5,239.5],T,info


def get_signals(T,e,p):
    x,stats=graph(T,e)
    gx=trust(x,stats)
    px=attenuate(p)
    ratio=np.minimum(1.,stats[:,0]/.5)
    combined=ratio[:,None]*gx+(1-ratio[:,None])*px
    return np.column_stack([x,stats,p,gx,px,combined]).astype("f")


@torch.inference_mode()
def profile(s,net,fn):
    d=ROOT/"profile"/s
    d.mkdir(parents=True,exist_ok=False)
    stats=dict(scene=s)
    torch.cuda.synchronize()
    started=tic=time.monotonic()
    def stamp(k):
        nonlocal tic
        torch.cuda.synchronize()
        t=time.monotonic()
        stats[k]=t-tic
        tic=t
        print(s,k,round(stats[k],5))
    src=register(s,d)
    stamp("track")
    c,z,k,T,info=sensors(src)
    stamp("ingest")
    g=build_seed(fn,src,d/"seed.sg16",k)
    stamp("seed")
    flow=edges(c,z,k)
    stamp("edges")
    phot=reference(c,z,k,T,g)
    stamp("image")
    signal=get_signals(T,flow,phot)
    stamp("pose")
    b=packet(c,z,k,T,g)
    b["signals"]=torch.tensor(signal,device="cuda")
    stamp("measure")
    out=propose(net,b,"live")
    field,alpha,owner=make(b,out["field"])
    stamp("inference")
    support=accumulate(field,alpha,owner,len(g),c,z,k,T)
    stamp("marginal")
    common=shared(b,c,z,k,T)
    stamp("shared")
    raw=response(field,alpha,len(g),support,common[-1])
    final=decorate(raw,common,k,T)
    stamp("decorate")
    f=d/"field.sgx"
    f.write_bytes(encode(final.cpu().numpy()))
    stamp("encode")
    stats.update(seconds=tic-started,writes=len(T),points=len(final),field=sha(f),seed_sha=sha(d/"seed.sg16"))
    old=json.loads((BANK/s/"mapper.json").read_text())
    assert old["sensor"]==info["sensor"]and old["camera_csv"]==info["camera"]
    oldpath=ROOT/"layered/direct/maps"/s
    rec,=[v for v in json.loads((oldpath/"sealed.json").read_text())if v["arm"]=="joint_11"]
    stats.update(same_seed=int(old["map_id"]==stats["seed_sha"]),same_map=int(rec["field"]==stats["field"]))
    return stats


if __name__=="__main__":
    os.umask(0o077)
    setup()
    cv2.setNumThreads(1)
    model,_=restore("joint",11)
    fn=mapper()
    emit.save("profile",[profile(s,model,fn)for s in TUM])
