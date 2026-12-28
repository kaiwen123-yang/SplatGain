"""Isolate appearance from all geometry and occlusion changes, at fixed on-disk bytes."""
import os
import sys
from unittest.mock import patch
import numpy as np
import torch
from experiments.v5_packets import inputs,BANK,DEV,ROOT,sha,atomic,run,json
from experiments.v4_sources import read,preload
from splatgain.v5_wire import decode
from experiments import v5_score as evaluation,v4_controls
from splatgain.v3x_compact import unpack

HOME=ROOT/"radiance"
ARMS=("baseline","sensor","anchor","blend","new_only")


def recolor(buf,rgb):
    import hashlib
    from splatgain.v5_wire import TYPE
    data=bytearray(buf[:-32])
    rec=np.frombuffer(data,dtype=TYPE,offset=40)
    rec["rgba"][:,1:]=np.rint(rgb.clip(0.,1.)*255)
    out=bytes(data)+hashlib.sha256(data).digest()
    assert np.array_equal(decode(out)[:,:11],decode(buf)[:,:11])
    return out


def fit(g,old,c,z,k,T):
    import gsplat
    h,w=z.shape[1:]
    V=torch.linalg.inv(g.new_tensor(T))
    mat=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    def render(geometry,rgb,v):
        return gsplat.rasterization(*(geometry[:,s].contiguous() for s in
               (slice(0,3),slice(3,7),slice(7,10),10)),rgb,v,mat[None].repeat(len(v),1,1),w,h,
               packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
    total=g.new_zeros((len(g),8))
    for i in range(0,len(T),5):
        batch=slice(i,i+5)
        v=V[batch].contiguous()
        ref,old_a,_=render(old,old[:,11:].contiguous(),v)
        aux=g.new_zeros(len(g),8,requires_grad=True)
        image,a,_=render(g,torch.cat([g[:,11:],aux],1),v)
        with torch.no_grad():
            rgb=image[...,:3]+.05*(1-a)
            prior=ref[...,:3]+.05*(1-old_a)
            target=g.new_tensor(c[batch])/255.
            measured=g.new_tensor(z[batch].astype("f"))/5000
            visible=(measured>=.3)&(measured<=8.)
            # Weight a real color observation by agreement with the new surface.
            # Where the initial surface was accurate it supplies an alternative.
            measured_w=(visible/(1+((measured-image[...,-1])/.06)**2))[...,None]
            prior_w=(visible&((measured-ref[...,-1]).abs()<=.1))[...,None]*old_a
            source=torch.cat([(target-rgb)*measured_w,measured_w*a,(prior-rgb)*prior_w,prior_w*a],-1)
        grad,=torch.autograd.grad(image[...,3:-1],aux,source)
        total+=grad
    d1=total[:,:3]/(total[:,3:4]+2)
    d2=total[:,4:7]/(total[:,7:8]+2)
    db=(total[:,:3]+total[:,4:7])/(total[:,3:4]+total[:,7:8]+2)
    return d1,d2,db


def build(s):
    preload()
    c,z,k,T,raw=inputs(BANK/s)
    source=ROOT/"competitive/maps"/s
    r,=[q for q in json.loads((source/"sealed.json").read_text()) if q["arm"]=="joint_11"]
    field=source/"joint_11.sgx"
    assert sha(field)==r["field"]
    blob=field.read_bytes()
    g=torch.from_numpy(decode(blob)).cuda()
    origin=torch.from_numpy(raw).cuda()
    d1,d2,db=fit(g,origin,c,z,k,T)
    limited=db.clone()
    limited[:len(raw)]=0
    d=HOME/"maps"/s
    d.mkdir(exist_ok=True,parents=True)
    rows=[]
    for a,delta in zip(ARMS,(None,d1,d2,db,limited),strict=True):
        p=d/(a+".sgx")
        if delta is None:
            if not p.exists():
                p.symlink_to(field)
            assert p.samefile(field)
        else:
            p.write_bytes(recolor(blob,(g[:,11:]+delta).cpu().numpy()))
        rows.append(dict(arm=a,field=sha(p),size=p.stat().st_size))
    atomic(d/"sealed.json",rows)


def score(s):
    out=HOME/"results"
    out.mkdir(parents=True,exist_ok=True)
    with patch.multiple(evaluation,MAPS=HOME/"maps",ARMS=ARMS,ALL=("compact",*ARMS)),patch.object(v4_controls,"ROOT",HOME):
        evaluation.score(s)
    rows=read(out/("panel_"+s+".csv"))
    prev,=[q for q in read(ROOT/"competitive/results"/("panel_"+s+".csv"))if q["arm"]=="joint_11"]
    for k in ("views","valid","ok10","ok2","edge10","abs_m","close","miss","r3_hit","r7_hit","obj3_hit","obj7_hit"):
        assert all(abs(float(r[k])-float(prev[k]))<1.e-6 for r in rows[1:]),(k,s)
    assert rows[1]["sse"]==prev["sse"]


def queue():
    tasks={"build_"+s:(set(),"v5_color",["build",s],[f"radiance/maps/{s}/sealed.json"])for s in DEV}
    batch=set(tasks)
    for s in DEV:
        tasks["score_"+s]=(batch,"v5_color",["score",s],[f"radiance/results/panel_{s}.csv"])
    run("radiance",tasks,5)
    rows=[r for s in DEV for r in read(HOME/"results"/("panel_"+s+".csv")) if r["arm"]!="compact"]
    v4_controls.save("color",rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        torch.cuda.set_per_process_memory_fraction(.15)
        {"build":build,"score":score}[sys.argv[1]](sys.argv[2])
