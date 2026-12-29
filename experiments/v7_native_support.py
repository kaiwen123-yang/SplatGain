"""Native SG16 evidence control. Reuse exact tracker measurements and the actual K proposals."""
import sys
import os
import json
import time
import ctypes
import fcntl
import hashlib
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
from experiments.v4_queue import run,ROOT,sha,atomic
from experiments.v4_sources import TUM,read
from experiments.v4_controls import save
from experiments.v5_summary import verify_group
from experiments.v7_k_stream import verify,STORE
from experiments.v7_native_support_check import GROUP,ACTORS,ARMS,PLANS
from splatgain.v3x_compact import DTYPE,unpack

HOME=ROOT/GROUP


def extension():
    file=Path(__file__).resolve().parents[1]/"src/splatgain/native/k_repeat.cpp"
    path=ROOT/"tmp"/("repeat-"+sha(file)[:24]+".so")
    with path.with_suffix(".lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            q=path.with_suffix(".part")
            subprocess.run(["g++","-std=c++17","-shared","-O3","-march=native","-fopenmp",
                            "-fPIC","-Wall","-Werror",str(file),"-o",str(q)],check=True)
            q.replace(path)
    fn=ctypes.CDLL(str(path)).repeat_support
    fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*6+[ctypes.c_int]
    fn.restype=ctypes.c_int
    return fn


def capture(frames,calib,poses,z,rgb,g,workers=4):
    out=np.empty((len(g),12),dtype="f")
    h,w=z.shape[1:]
    assert poses.shape==(frames,3,4)and z.shape==(frames,h,w)and rgb.shape==(*z.shape,3)
    assert g.shape==(len(g),14)and calib.shape==(4,)
    args=[np.ascontiguousarray(t,dtype=v)for t,v in
              zip((calib,poses,z,rgb,g,out),("f","f","<u2","u1","f","f"),strict=True)]
    fn=extension()
    start=time.perf_counter()
    status=fn(frames,len(g),h,w,*(p.ctypes.data for p in args),workers)
    compute=time.perf_counter()-start
    assert status==0 and np.isfinite(out).all()and (out>=0).all()
    assert (out[:,2]<=out[:,1]).all()and (out[:,5]<=out[:,4]).all()
    return out,compute


def input_data(src,count):
    a=np.loadtxt(src/"gt_trajectory.csv",skiprows=1,delimiter=",",usecols=tuple(range(1,8)))
    assert a.shape==(count,7)
    M=Rotation.from_quat(a[:,3:]).inv().as_matrix()
    poses=np.concatenate([M,(-M@a[:,:3,None])],axis=-1)
    dtype=np.dtype([("rgb","u1",(120,160,3)),("depth","<u2",(120,160))])
    values=np.fromfile(src/"coarse.bin",dtype=dtype,offset=16)
    assert len(values)==count
    return np.array([131.25,131.25,79.625,59.625]),poses,values["depth"],values["rgb"]


def replace(raw,x,colour=None):
    data=bytearray(raw[:-32])
    records=np.frombuffer(data,dtype=DTYPE,offset=40)
    assert len(records)==len(x)and (x>=0.).all()and (x<=255.).all()
    records["alpha"]=np.rint(x)
    if colour is not None:
        records["rgb"]=np.rint(colour.clip(0,1)*255.)
    return bytes(data)+hashlib.sha256(data).digest()


def moves(raw,seed,b):
    g=unpack(raw)
    f=unpack(seed)
    n=len(f)
    actual=np.rint(g[:,10]*255.).astype("f")
    original=np.zeros_like(actual)
    original[:n]=np.rint(f[:,10]*255.)
    total=b[:,:3]+b[:,3:6]
    agree,conflict,clear=total.T
    observed=agree+conflict
    two=(b[:,0]>0)&(b[:,3]>0)
    through=(b[:,2]>0)&(b[:,5]>0)
    photo=b[:,7:10]/np.maximum(.00001,b[:,6:7])
    error=np.abs(photo-g[:,11:]).mean(1)
    stable=(agree>=2)&(agree>2.*clear)&(error<.18)
    reliable=stable&(two|(agree>=5))
    ghost=(clear>=2)&(clear>1.5*agree)
    down=actual<original
    born=np.arange(len(g))>=n
    allowed=(down&ghost)|(~down&stable)
    hard=(down&ghost&through)|(~down&reliable&(clear<=.5))
    sparse=(down&ghost)|(born&reliable&(clear<=.5))
    proof=(agree+.25)/(observed+.5)
    extent=np.clip((clear-.6*agree)/np.maximum(1.,observed),0.,1.)*(clear>=2)
    attenuation=1.-.88*extent
    soft=original+(actual-original)*np.where(down,1.-proof,proof)
    gated=np.where(allowed,actual,original)
    # A matched analytic control uses the same attenuation on the unedited slots.
    candidates=dict(empty=original,full=actual,stable=gated,strict=np.where(hard,actual,original),
                   sparse=np.where(sparse,actual,original),soft=soft,prior=original*attenuation,
                   trimmed=gated*attenuation,extra=actual*attenuation,only_old=np.where(born,0.,actual),
                   only_new=np.where(born,actual,original))
    result={a:replace(raw,x)for a,x in candidates.items()}
    w=.40*np.clip((agree-1.)/6.,0.,1.)*(error<.13)
    result["colour"]=replace(raw,candidates["trimmed"],g[:,11:]+w[:,None]*(photo-g[:,11:]))
    assert result["full"]==raw and tuple(result)==PLANS
    return result,original


def build(s):
    d=HOME/s
    d.mkdir(parents=True,exist_ok=True)
    stats=[]
    start_key=None
    for actor in ACTORS:
        src=STORE/actor/s
        info=verify(s,actor,src)
        raw=(src/"field.sg16").read_bytes()
        seed=(src/"seed.sg16").read_bytes()
        g=unpack(raw)
        n=info["writes"]
        if start_key is None:
            start_key=(info["camera"],info["sensor"])
        assert start_key==(info["camera"],info["sensor"])
        inputs=input_data(src/"tracker/mav0",n)
        b,elapsed=capture(n,*inputs,g)
        result,x=moves(raw,seed,b)
        old=len(unpack(seed))
        for plan,item in result.items():
            tag=actor+"__"+plan
            values=np.rint(unpack(item)[:,10]*255.)
            p=d/(tag+".sg16")
            p.with_suffix(".part").write_bytes(item)
            p.with_suffix(".part").replace(p)
            stats.append(dict(scene=s,arm=tag,provider=actor,plan=plan,field=sha(p),parent=info["map_id"],
                 seed=info["initial"],sensor=info["sensor"],camera=info["camera"],writes=n,points=len(g),
                 old=old,reduced=int((values<x).sum()),raised=int((values[:old]>x[:old]).sum()),
                 born=int((values[old:]>0).sum()),count_seconds=elapsed))
        print(s,actor,elapsed,flush=True)
    assert tuple(t["arm"]for t in stats)==ARMS
    atomic(d/"sealed.json",stats)
    save(GROUP+"_"+s,stats)


def evaluate(s):
    from experiments.v4_read import evaluate as assess
    folder=HOME/s
    rows=json.loads((folder/"sealed.json").read_text())
    assert tuple(t["arm"]for t in rows)==ARMS
    files=[(q["arm"],folder/(q["arm"]+".sg16"),q["field"])for q in rows]
    save(GROUP+"_score_"+s,assess(s,files,HOME/"views"/s,"symmetric"))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s=sys.argv[1:]
        assert task in ("build","score")and s in TUM
        (build if task=="build"else evaluate)(s)
    else:
        verify_group(ROOT,"k_system",28)
        tasks={"map_"+s:(set(),"v7_native_support",["build",s],[f"{GROUP}/{s}/sealed.json",
                 f"results/{GROUP}_{s}.csv"])for s in TUM}
        done=set(tasks)
        for s in TUM:
            tasks["read_"+s]=(done,"v7_native_support",["score",s],[f"results/{GROUP}_score_{s}.csv"])
        run(GROUP,tasks,2)
        for tag in ("","_score"):
            save(GROUP+tag,[v for s in TUM for v in read(ROOT/f"results/{GROUP}{tag}_{s}.csv")])
