"""Follow up the high-input GOFusion control with matching RGB-D rows on SplatGain."""
import ctypes
import json
from itertools import product,islice
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_sources import read
from experiments.v4_controls import save
from experiments.v8_icl_data import HOME,key,get,SMALL
from experiments.v8_icl_strong import MAIN,resized,baseline
from experiments.v8_icl_read import targets,slots
from experiments.v8_native import NATIVE,verify
from experiments.v8_store import gpu,init,parts
from experiments.v8_condition_color import paint
from experiments.v8_direction_check import LIB
from experiments.v8_radiance import layers,draw
from experiments.v8_ray_compare import frozen_output,READS,counts,library
from experiments.v5_score import geometry,ssim
from splatgain.v3x_compact import unpack
from splatgain.v5_wire import decode
from splatgain.v8_deploy import load
from splatgain.v8_finish import sealed
from splatgain.v8_condition import condition
from splatgain.v8_adjoint import transport
from splatgain.v8_direction import finish,native
from splatgain.v8_radiance import unpack as read_colour

SOURCES=Path(__file__).resolve().parents[1]/"src/splatgain/native"
ROOT_OUT=HOME/"grids"
WIDTHS=(160,320,640)
SPACING=(4,3)
ARMS=("base","odds","vector")
TASKS=tuple(product(MAIN,WIDTHS,SPACING))


def title(args,w,delta):
    return key(*args,"w"+str(w),"s"+str(delta))


def compile_to(w,path):
    assert w in WIDTHS and not path.exists()
    flags=subprocess.check_output(["pkg-config","--cflags","--libs","libpng","libcrypto"],text=True).split()
    subprocess.run(["nvcc","-O3","-std=c++17","-arch=sm_120","--shared","-Xcompiler","-pthread,-fPIC",
        "-DSG_COMPACT_SEED","-DSG_COARSE",f"-DSG_GRID_WIDTH={w}",str(SOURCES/"v8_grid.cu"),"-o",str(path),*flags],
        check=True)


def binary(w):
    return ROOT_OUT/f"native_{w}.so"


def build_library(w):
    ROOT_OUT.mkdir(exist_ok=True,parents=True)
    compile_to(w,binary(w))


def get_inputs(args,w):
    if w==160:
        data,k=get(*args,packet=False),SMALL
    else:
        data,k=resized(args,w)
    t,c,z=data
    assert c.shape==(len(t),3*w//4,w,3)and z.shape==c.shape[:3]
    return t,c,z,k


def constructor(t,c,z,k,w,delta,lib):
    from hashlib import sha256
    assert w in WIDTHS and delta in SPACING and z.shape==(len(t),3*w//4,w)
    stride=delta*w//160
    sites=((w+stride-1)//stride)*((3*w//4+stride-1)//stride)
    assert sites*len(t)*w*(3*w//4)//64<2**31
    fn=ctypes.CDLL(str(lib)).build_grid
    fn.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_float]*4
    fn.restype=ctypes.c_int
    with TemporaryDirectory(dir=ROOT/"tmp",prefix="grid-test-")as folder:
        d=Path(folder)
        stamp="#timestamp [ns],filename\n"+"".join(f"{i+1},{8*i:06d}.png\n"for i in range(len(t)))
        for key_name in ("rgb0","depth0"):
            (d/key_name).mkdir()
            (d/key_name/"data.csv").write_text(stamp)
        digest=sha256()
        with (d/"coarse.bin").open("xb")as file:
            file.write(struct.pack("<4I",0x53474337,w,3*w//4,len(t)))
            for x,y in zip(c,z,strict=True):
                row=x.tobytes()+y.astype("<u2",copy=False).tobytes()
                digest.update(row)
                file.write(row)
        from scipy.spatial.transform import Rotation
        lines=["timestamp,px,py,pz,qx,qy,qz,qw"]
        for i,(a,q) in enumerate(zip(t,Rotation.from_matrix(t[:,:3,:3]).as_quat(),strict=True)):
            lines.append(str(i+1)+","+",".join(format(x,".17g")for x in (*a[:3,3],*q)))
        (d/"gt_trajectory.csv").write_text("\n".join(lines)+"\n")
        recovered=np.loadtxt(d/"gt_trajectory.csv",delimiter=",",skiprows=1)
        cameras=t.copy()
        cameras[:,:3,:3]=Rotation.from_quat(recovered[:,4:8]).as_matrix()
        assert np.allclose(t,cameras,rtol=0.,atol=2.e-6)
        out=d/"seed.sg16"
        if fn(os.fsencode(d),os.fsencode(out),w,stride,*k):
            raise RuntimeError("high-resolution constructor failed")
        result=unpack(out.read_bytes())
    assert 0<len(result)<=sites*len(t)
    return result,cameras,digest.hexdigest()


@torch.no_grad()
def bundle(start,t,c,z,k):
    """Same guard, colour, neural edit and directional fit for each calibrated stream."""
    guarded,p=condition(start,c,z,k,t,NATIVE/"guard.so",threads=3)
    fields=tuple(gpu(decode(g)) for g in guarded)
    colours=transport(fields,gpu(t),k,gpu(z.astype("f")*.2),gpu(c,torch.uint8),NATIVE/"adjoint.so",
                      anchored=True,batch=2)
    a,b=(sealed(v,u.cpu().numpy(),True)for v,u in zip(guarded,colours,strict=True))
    base=struct.pack("<I",len(a))+a+b
    fields=tuple(gpu(g)for g in parts(base))
    p=paint(p,fields)
    meta,=read(ROOT/"results/protected_inference.csv")
    net=load("odds",ROOT/"release"/meta["file"],meta["sha256"])
    edited,_,_=net(fields,p,chunk=32)
    a,b=(sealed(v,g.cpu().numpy())for v,g in zip(guarded,edited,strict=True))
    field=struct.pack("<I",len(a))+a+b
    assert len(field)==len(base)
    directional=finish(field,(t,c,z),k,native(LIB),3,batch=2)
    after,_=read_colour(directional)
    before=parts(field)
    assert all(np.array_equal(v[:,:11],q[:,:11])for v,q in zip(before,after,strict=True))
    return (base,field,directional),before,p,net


@torch.no_grad()
def build(args,w,delta,publish=True,lib=None,prefix=None):
    assert (args,w,delta)in TASKS
    if publish:
        assert lib is None and prefix is None
    init()
    verify()
    t,c,z,k=get_inputs(args,w)
    if prefix:
        t,c,z=t[:prefix],c[:prefix],z[:prefix]
    start,t,identity=constructor(t,c,z,k,w,delta,lib or binary(w))
    if not prefix:
        source=(baseline.DEST/key(*args) if w==160 else HOME/"high"/key(*args,str(w)))
        info=json.loads((source/"receipt.json").read_text())
        assert identity==info["sensor"] and info["report"]["valid"]==1
    (base,field,directional),before,p,net=bundle(start,t,c,z,k)
    rows=[]
    index=[]
    tag=title(args,w,delta)
    out=ROOT_OUT/tag
    if publish:
        out.mkdir(exist_ok=False,parents=True)
    for arm,buf in zip(ARMS,(base,field,directional),strict=True):
        rows.append(dict(scene=key(*args),width=w,spacing=delta,arm=arm,stride=delta*w//160,frames=len(t),
                  old=len(before[0]),new=len(before[1]),size=len(buf),groups=0 if arm=="base" else len(p["r"]),
                  max_error=0. if arm=="base" else float(net.summary()[:,0].max())))
        if publish:
            path=out/(arm+".bin")
            with path.open("xb")as file:
                file.write(buf)
            assert path.read_bytes()==buf
            index.append(dict(arm=arm,field=sha(path),size=len(buf)))
    if publish:
        atomic(out/"sealed.json",index)
        save("grid_"+tag,rows)
    print(rows,flush=True)
    return (base,field,directional),rows


def files(args,w,delta):
    out=ROOT_OUT/title(args,w,delta)
    record=json.loads((out/"sealed.json").read_text())
    assert tuple(v["arm"]for v in record)==ARMS
    for item in record:
        filename=out/(item["arm"]+".bin")
        assert sha(filename)==item["field"] and filename.stat().st_size==item["size"]
        yield filename.read_bytes()


@torch.inference_mode()
def evaluate(args,w,delta,buffers,ids):
    from experiments.v3o_controls import metric
    from collections import Counter
    cnn=metric()
    func=library()
    a,b,d=buffers
    bodies=[tuple(gpu(z) for z in parts(q))for q in (a,b)]
    colours=layers(d)
    photos={tag:Counter() for tag in ARMS}
    geo={(tag,k):Counter()for tag,k in product(ARMS,READS)}
    channels=0
    samples=iter(targets(args[0],ids))
    while batch:=list(islice(samples,4)):
        ctx=geometry([x[0] for x in batch])
        calib,V,image,_,_,_,_,absent=ctx
        mesh=gpu(np.stack([v[1] for v in batch]),torch.double)
        measured=(mesh>=.3)&(mesh<=8.)
        ref=image.float().permute(0,3,1,2).contiguous()
        for tag in ARMS:
            if tag!="vector":
                depth,pic,_=frozen_output(bodies[ARMS.index(tag)],ctx,func)
            else:
                z,rgb=draw(colours,V,calib[0],480,640,absent)
                assert torch.equal(depth[...,0].double(),z)
                pic=(255.*rgb).clamp(0.,255.).byte()
            pred=pic.float().permute(0,3,1,2).contiguous()
            photos[tag].update(dict(sse=(ref-pred).square().sum(dtype=torch.double),
                   ssim=ssim(ref/255.,pred/255.).sum(),lpips=cnn(ref/127.5-1.,pred/127.5-1.).double().sum()))
            if tag=="vector":
                continue
            for i,(r,v)in enumerate(zip(READS,counts(depth,ctx),strict=True)):
                err=depth[...,i].double()-mesh
                present=measured&(depth[...,i]>0.)
                geo[tag,r].update(dict(**v,mesh_valid=measured.sum(),mesh10=(present&(err.abs()<=.10)).sum(),
                                  mesh2=(present&(err.abs()<=.02)).sum(),mesh_close=(present&(err<-.10)).sum()))
        channels+=image.numel()
    rows=[]
    for arm,m in product(ARMS,READS):
        values=geo["odds"if arm=="vector"else arm,m]
        sse=int(photos[arm]["sse"])
        rows.append(dict(scene=key(*args),width=w,spacing=delta,arm=arm,reader=m,views=len(ids),channels=channels,sse=sse,
                  psnr=10.*np.log10(channels*255**2/sse),ssim=float(photos[arm]["ssim"])/len(ids),
                  lpips=float(photos[arm]["lpips"])/len(ids),**{k:int(v)for k,v in values.items()}))
    return rows


def grade(args,w,delta):
    init()
    q=evaluate(args,w,delta,tuple(files(args,w,delta)),slots(args[0])[1])
    save("grid_read_"+title(args,w,delta),q)


def queue():
    assert (ROOT/"receipts/icl_strong2.exit").read_text().strip()=="0"
    jobs={str(w):(set(),"v8_grid",["native",str(w)],[f"icl/grids/native_{w}.so"])for w in WIDTHS}
    for args,w,s in TASKS:
        tag=title(args,w,s)
        output=[f"icl/grids/{tag}/{name}"for name in ("sealed.json",*(a+".bin" for a in ARMS))]
        jobs["write_"+tag]=({str(w)},"v8_grid",["write",str(w),str(s),*args],output+[f"results/grid_{tag}.csv"])
    deps=set(jobs)
    for args,w,s in TASKS:
        tag=title(args,w,s)
        jobs["read_"+tag]=(deps,"v8_grid",["read",str(w),str(s),*args],[f"results/grid_read_{tag}.csv"])
    run("grid",jobs,4)
    for name in ("grid","grid_read"):
        save(name,[row for v in TASKS for row in read(ROOT/f"results/{name}_{title(*v)}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    elif sys.argv[1]=="native":
        build_library(int(sys.argv[2]))
    else:
        op,w,d,*args=sys.argv[1:]
        assert (tuple(args),int(w),int(d)) in TASKS
        {"write":build,"read":grade}[op](tuple(args),int(w),int(d))
