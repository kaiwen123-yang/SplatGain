"""Independent SplatGain v7 inference. Registered TUM RGB-D only, no query dataset imports."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .v7_observe import packet
from .v7_anchor import AnchorUpdate
from .v7_pose import graph,trust
from .v7_coverage import critical,adjust
from .v7_admission import response
from .v7_marginal import accumulate,make
from .v7_rgb import correct
from .v7_rim import details
from .v6_section import sample,restrict
from .v6_budget import evidence
from .v3x_compact import unpack
from .v5_wire import encode,decode

INPUT_K=(525.,525.,319.5,239.5)
POLICIES=("links","light","protected")


def sha(path):
    with Path(path).open("rb")as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def initialize():
    torch.set_num_threads(1)
    if not torch.cuda.is_available()or not torch.cuda.is_bf16_supported():
        raise RuntimeError("needs BF16-capable NVIDIA CUDA")
    import gsplat
    # Upstream wheel or a previously compiled compatible D57 extension.
    try:
        import gsplat_cuda
    except ModuleNotFoundError as e:
        if e.name!="gsplat_cuda":
            raise
    else:
        import sys
        gsplat.csrc=gsplat_cuda
        sys.modules["gsplat.csrc"]=gsplat_cuda


def load_weights(path,digest):
    if sha(path)!=digest:
        raise ValueError("bundle digest mismatch")
    model=AnchorUpdate("joint")
    expected=model.state_dict()
    with np.load(path,allow_pickle=False)as data:
        if len(data.files)!=len(expected) or set(expected)!=set(data.files):
            raise ValueError("invalid state dictionary")
        values={}
        for k,t in expected.items():
            v=data[k]
            if v.dtype!=np.float32 or v.shape!=tuple(t.shape) or not np.isfinite(v).all():
                raise ValueError("invalid inference tensor")
            values[k]=torch.from_numpy(v)
    model.load_state_dict(values,strict=True)
    return model.eval().cuda()


def unpack_stream(src):
    with (src/"gt_trajectory.csv").open()as stream:
        rows=list(csv.DictReader(stream))
    count=len(rows)
    if not 7<=count<=1024:
        raise ValueError("requires 7 to 1024 admitted RGB-D map observations")
    T=np.tile(np.eye(4),(count,1,1))
    T[:,:3,3]=[[float(q["p"+j]) for j in "xyz"]for q in rows]
    T[:,:3,:3]=Rotation.from_quat([[float(q["q"+j])for j in "xyzw"]for q in rows]).as_matrix()
    raw=src/"fine.bin"
    if raw.stat().st_size!=24+count*640*480*5:
        raise ValueError("incomplete native stream")
    with raw.open("rb")as f:
        import struct
        if struct.unpack("<II4f",f.read(24))!=(640,480,*INPUT_K):
            raise ValueError("unsupported sensor intrinsics")
    table=np.memmap(raw,offset=24,mode="r",dtype=[("rgb","u1",(480,640,3)),("z","<u2",(480,640))])
    e=np.fromfile(src/"links.f64",dtype="<f8").reshape(-1,19)
    if not np.isfinite(e).all()or (e[:,:2]<0).any() or (e[:,:2]>=count).any():
        raise ValueError("invalid track correspondences")
    return table["rgb"],table["z"],list(INPUT_K),T,e


def pose_features(T,e):
    x,stats=graph(T,e)
    gx=trust(x,stats)
    combined=np.minimum(1.,stats[:,:1]/.5)*gx
    return np.column_stack([x,stats,np.zeros((len(T),11)),gx,np.zeros_like(gx),combined]).astype("f")


def measurements(c,z):
    d=torch.from_numpy(np.array(z,dtype="<u2",copy=True)).cuda().float()
    d=torch.where((d>=1500)&(d<=40000),d/5000.,0.)
    return d,torch.from_numpy(np.ascontiguousarray(c)).cuda()


def candidates(c,z,k,T,pair,cap):
    extra,flanks=sample(c,z,k,T,confirm=2,prepared=pair)
    add,info,mask=details(c,z,k,T,cap=cap,voxel=1.8,prepared=pair)
    ok,_,breach,__,span,color,_=info.unbind(1)
    vote=(mask[:,0]>0)&(ok>=3)&(breach==0)&(span>.02)&(color<.12)
    return torch.cat([extra,add[vote]]),flanks


def apply(b,out,c,z,k,T,pair,extra,flank,policy):
    """Use the same auxiliary ray estimator for old and new atoms."""
    if policy not in POLICIES:
        raise ValueError(policy)
    n=len(b["g"])
    g,a,ids=make(b,out["field"])
    rate=4 if policy=="light" else 1
    risk=accumulate(g,a,ids,n,c,z,k,T,rate=rate,prepared=pair,batch=8)
    if policy=="protected":
        reserve=critical(b["g"],k,T,pair[0])
        revised=adjust(g,a,n,risk,reserve,veto=True)
    else:
        gain=b["g"][:,10]
        reverse=(gain+.40*gain*(1-gain)).contiguous()
        src=torch.full((n,),-1,dtype=torch.int32,device=g.device)
        stats=accumulate(b["g"],reverse,src,n,c,z,k,T,rate=rate,prepared=pair,batch=8)
        revised=response(g,a,n,risk,stats)
    influence=evidence(revised,flank,k,T)
    field=torch.cat([restrict(revised,influence,1.3),extra])
    field[:,11:]=(field[:,11:]+.8*correct(field,b["g"],k,T,pair)).clamp(0,1)
    return field


@torch.inference_mode()
def map_inputs(net,c,z,k,T,g,e,policy):
    """Depth in 1/5000 m units. T is camera to world. All inputs are write-only."""
    if not 7<=len(z)==len(c)==len(T)<=1024 or c.shape!=(*z.shape,3) or z.dtype!=np.uint16 or c.dtype!=np.uint8:
        raise ValueError("invalid RGB-D input")
    if not np.isfinite(T).all()or T.shape!=(len(z),4,4) or not np.isfinite(k).all()or min(k[:2])<=0:
        raise ValueError("invalid camera")
    pair=measurements(c,z)
    extra,flank=candidates(c,z,k,T,pair,1152 if policy=="light"else 2500)
    b=packet(c,z,k,T,g,prepared=pair,batch=10)
    b["signals"]=torch.tensor(pose_features(T,e),device="cuda")
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(b,"live")
    result=apply(b,out,c,z,k,T,pair,extra,flank,policy)
    return encode(result.cpu().numpy())


def seed(lib,src,file,k):
    fn=ctypes.CDLL(str(lib)).produce_seed
    fn.argtypes=[ctypes.c_char_p,ctypes.c_char_p]+[ctypes.c_float]*4
    fn.restype=ctypes.c_int
    status=fn(os.fsencode(src),os.fsencode(file),k[0]/4,k[1]/4,(k[2]-1)/4,(k[3]-1)/4)
    if status:
        raise RuntimeError("native seed failed")
    return unpack(file.read_bytes())


def main():
    parser=argparse.ArgumentParser(description="Single-sequence v7 inference, with no training or evaluation data.")
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--build-root",type=Path,required=True)
    parser.add_argument("--policy",choices=POLICIES,default="protected")
    parser.add_argument("--threads",type=int,default=12)
    p=parser.parse_args()
    os.umask(0o077)
    build=p.build_root.resolve()
    os.environ["SG_RUN"]=str(build)
    (build/"tmp").mkdir(exist_ok=True,parents=True)
    if not all((p.input/f).is_file()for f in ("rgb.txt","depth.txt")):
        parser.error("provide a registered 640 x 480 TUM folder with rgb.txt and depth.txt")
    if p.output.exists() or not 1<=p.threads<=64:
        parser.error("output must be a new directory and thread count must be in [1,64]")
    app=build/"native/track"
    lib=build/"native/seed.so"
    if not (app.is_file()and lib.is_file()):
        parser.error("build the native tracking and seed stages first")
    initialize()
    net=load_weights(p.weights,p.sha256)
    d=p.output.resolve()
    d.mkdir(exist_ok=False,parents=True)
    start=time.monotonic()
    with (d/"front.log").open("xb")as stream:
        subprocess.run([app,"--input",p.input.resolve(),"--out",d/"tracker","--stride","4","--method","orb",
            "--features","512","--threads",str(p.threads),"--refit","direct","--alignment","symmetric"],
            stdout=stream,env=dict(os.environ,OMP_NUM_THREADS=str(p.threads),OMP_WAIT_POLICY="PASSIVE"),check=True)
    src=d/"tracker/mav0"
    c,z,k,T,e=unpack_stream(src)
    g=seed(lib,src,d/"seed.sg16",k)
    buf=map_inputs(net,c,z,k,T,g,e,p.policy)
    f=d/"field.sgx"
    f.write_bytes(buf)
    pts=decode(f.read_bytes())
    result=dict(writes=len(T),points=len(pts),bytes=len(buf),field=sha(f),policy=p.policy,
                model=p.sha256,track=sha(app),seed=sha(lib),elapsed_after_load=time.monotonic()-start)
    (d/"result.json").write_text(json.dumps(result,sort_keys=True)+"\n")
    print(json.dumps(result))


if __name__=="__main__":
    main()
