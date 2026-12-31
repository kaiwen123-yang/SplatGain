"""Separate measurement time from map formation on the four fr1 development recordings.

Motion capture is explicitly a supplied-pose diagnostic. It never enters the timed mapper.
"""
from hashlib import sha256
from itertools import product,islice
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha,atomic
from experiments.v4_controls import save
from experiments.v4_sources import TUM,read
from experiments.v5_score import geometry,probes,ssim
from experiments.v8_store import init,gpu,parts,V7
from experiments.v8_real_grid import frames,LEVEL
from experiments.v9_shifts import clock
from experiments.v8_grid import constructor,binary,bundle,verify
from experiments.v8_balance import Retry
from experiments.v8_support_field import LIB as SUPPORT
from experiments.v8_direction_check import LIB
from experiments.v8_radiance import layers,projected
from experiments.v8_grade import join
from experiments.v8_ray_compare import frozen_output,library,counts,READS
from experiments.v8_icl_strong import configuration
from experiments import v8_icl_go as go
from splatgain import v8_residual as solver,v8_unranged as light
from splatgain.v8_context import means,reshape
from splatgain.v8_direction import native,finish

HOME=ROOT/"v9/repose"
TIMES=("tracker","rgb","depth")
WIDTHS=(160,640)
TASKS=tuple(product(TUM,TIMES,WIDTHS))
OWN=("base","odds","vector","context","mass")
READERS=("expected","band_ray")


def tag(s,pose,w):
    return f"{s}_{pose}_{w}"


def coordinates(s,t):
    # Build the same RGB and depth timestamp associations on the CPU for both phases.
    import experiments.v9_shifts as methods
    def cpu(y,dtype=torch.float):
        return torch.as_tensor(np.ascontiguousarray(y),dtype=dtype)
    with patch.object(methods,"gpu",cpu):
        inv,matched,q,valid=clock(s,cpu(t,torch.double))
    assert valid.all() and len(t)-int(matched.sum())==int(s=="1_desk2")
    m=matched.numpy()
    ref=np.linalg.inv(inv.numpy()[m])
    q=q.numpy()
    live=t[m]
    first=live[0]
    align=first@np.linalg.inv(ref[0])
    poses={"tracker":live}
    query={}
    for j,kind in enumerate(TIMES[1:]):
        poses[kind]=align[j]@ref[:,j]
        query[kind]=align[j]@q[:,j]
        assert np.allclose(poses[kind][0],first,atol=1.e-10,rtol=0.)
    return m,poses,query


def source(s,pose,w):
    t,c,z,k,rec=frames(s,w)
    valid,poses,_=coordinates(s,t)
    c=c[valid]
    z=z[valid]
    t=poses[pose]
    names=read(V7/"resolution"/LEVEL[w]/"inputs"/s/"tracker/mav0/rgb0/data.csv")
    stamps=[int(x["#timestamp [ns]"])for x,good in zip(names,valid,strict=True)if good]
    assert len(stamps)==len(set(stamps))==len(t) and sorted(stamps)==stamps
    h=sha256()
    for a,b in zip(c,z,strict=True):
        h.update(a.tobytes()+b.astype("<u2").tobytes())
    if valid.all():
        assert h.hexdigest()==rec["sensor"]
    return t,c,z,k,h.hexdigest(),stamps


def sensor(d,t,c,z,k,stamps):
    import cv2
    from scipy.spatial.transform import Rotation
    from experiments.v3ad_baseline import files
    src=d/"mav0"
    for f in ("rgb0","depth0"):
        (src/f/"data").mkdir(exist_ok=False,parents=True)
    table=["#timestamp [ns],filename"]
    rows=["timestamp,px,py,pz,qx,qy,qz,qw"]
    for i,(stamp,T,x,y)in enumerate(zip(stamps,t,c,z,strict=True)):
        fname=f"{8*i:06d}.png"
        assert cv2.imwrite(str(src/"rgb0/data"/fname),x[:,:,::-1])
        assert cv2.imwrite(str(src/"depth0/data"/fname),y)
        rot=Rotation.from_matrix(T[:3,:3]).as_quat()
        rows.append(str(stamp)+","+",".join(format(float(v),".17g")for v in (*T[:3,3],*rot)))
        table.append(f"{stamp},{fname}")
    for f in ("rgb0","depth0"):
        (src/f/"data.csv").write_text("\n".join(table)+"\n")
    for f in ("cam0","cam1"):
        (src/f).symlink_to(src/"rgb0",target_is_directory=True)
    (src/"gt_trajectory.csv").write_text("\n".join(rows)+"\n")
    batch,h=files(src)
    assert len(batch)==len(t)
    out=d/"config"
    out.mkdir()
    W=z.shape[-1]
    configure=configuration(W)
    K=np.array([[k[0],0,k[2]],[0,k[1],k[3]],[0,0,1.]])
    for file in (go.CONFIG,"okvis2.yaml","se2.yaml"):
        raw=(go.EXTERNAL/"external/1_desk/config"/file).read_text()
        (out/file).write_text(configure(raw,K,file))
    assert sha(out/go.CONFIG)==go.PARAMS
    return src,stamps,h


def external(s,pose,w,publish=True,prefix=None):
    t,c,z,k,h,stamps=source(s,pose,w)
    if prefix:
        assert not publish
        t,c,z,stamps=t[:prefix],c[:prefix],z[:prefix],stamps[:prefix]
    name=tag(s,pose,w)
    def load(d,T,C,D,_):
        return sensor(d,T,C,D,k,stamps)
    with TemporaryDirectory(dir=ROOT/"tmp",prefix="native-pose-")as tmp,patch.object(go,"sensor",load):
        target=HOME/"external"/name if publish else Path(tmp)/"job"
        row=go.perform(target,(t,c,z),name,Path(tmp))
        rec=json.loads((target/"receipt.json").read_text())
        if not prefix:
            assert rec["sensor"]==h
    if publish:
        save("v9_pose_go_"+name,[row])
    return row


@torch.no_grad()
def make(s,pose,w,publish=True):
    init()
    verify()
    t,c,z,k,identity,_=source(s,pose,w)
    seed,t,observed=constructor(t,c,z,k,w,4,binary(w))
    assert identity==observed
    retry=Retry()
    with patch.object(solver,"solve",retry):
        payloads,before,packet,net=bundle(seed,t,c,z,k)
    assert retry.observed==2*len(packet["r"])
    stream=(t,c,z)
    colour=means(stream,k)
    physical=reshape(payloads[1],stream,k,SUPPORT,1.)
    field=finish(physical,stream,k,native(LIB),3,batch=2)
    outputs=dict(zip(OWN,(*payloads,colour+payloads[2],colour+field),strict=True))
    label=tag(s,pose,w)
    info=dict(scene=s,pose=pose,width=w,writes=len(t),removed=int(s=="1_desk2"),points=sum(len(v)for v in before),
              calls=retry.observed,retried=retry.retried,extended=retry.extended,max_error=float(net.summary()[:,0].max()))
    if publish:
        home=HOME/label
        home.mkdir(exist_ok=False,parents=True)
        names={}
        for a,b in outputs.items():
            p=home/(a+".bin")
            with p.open("xb")as f:
                f.write(b)
            assert p.read_bytes()==b
            names[a]=dict(size=len(b),sha=sha(p))
        atomic(home/"record.json",dict(stream=identity,entries=names))
        save("v9_pose_write_"+label,[dict(arm=a,size=len(b),**info)for a,b in outputs.items()])
    print(info,flush=True)
    return outputs


def reopen(s,pose,w):
    root=HOME/tag(s,pose,w)
    item=json.loads((root/"record.json").read_text())
    records=item["entries"]
    assert set(records)==set(OWN)
    external=json.loads((HOME/"external"/tag(s,pose,w)/"receipt.json").read_text())
    assert external["sensor"]==item["stream"]
    output={}
    for a in OWN:
        p=root/(a+".bin")
        assert p.stat().st_size==records[a]["size"]and sha(p)==records[a]["sha"]
        output[a]=p.read_bytes()
    return output


def observer(s,pose,w):
    table=list(probes(s))
    _,_,poses=coordinates(s,frames(s,w)[0])
    assert len(table)==len(poses["rgb"])
    # The original evaluation camera is independently reproduced at the shared first anchor.
    assert np.allclose(np.stack([x[0]for x in table]),poses["rgb"],atol=5.e-6,rtol=0.)
    for i,item in enumerate(table):
        if pose=="tracker":
            yield item
        else:
            yield (poses[pose][i],*item[1:])


@torch.inference_mode()
def grade(s,pose,w,items=None):
    from experiments.v3h_render import scene
    from experiments.v3o_controls import metric
    init()
    publish=items is None
    name=tag(s,pose,w)
    if publish:
        items=reopen(s,pose,w)
    fields={a:tuple(gpu(g)for g in parts(items[a]))for a in ("base","odds")}
    models={"vector":(layers(items["vector"]),None)}
    from splatgain.v8_context import split
    for a in ("context","mass"):
        g,p=split(items[a],"cuda")
        models[a]=layers(g),p
    fields["mass"]=tuple(g for g,q in models["mass"][0])
    if publish:
        with patch.object(go,"DEST",HOME/"external"):
            _,file=go.receipt(name)
        if file:
            fields["go"]=scene(file)
    geo={(a,m):Counter()for a in fields for m in READERS}
    colours={a:Counter()for a in (*OWN,*(("go",)if "go"in fields else()))}
    it=observer(s,pose,w)
    fn=library()
    cnn=metric()
    count=0
    while batch:=list(islice(it,4)):
        ctx=geometry(batch)
        K,V,rgb,truth,valid,edge,_,lost=ctx
        ref=rgb.float().permute(0,3,1,2).contiguous()
        pics={}
        depths={}
        for a,g in fields.items():
            z,pic,_=frozen_output(g,ctx,fn)
            selected=z[...,[READS.index(k)for k in READERS]]
            for mode,q in zip(READERS,counts(selected,ctx),strict=True):
                geo[a,mode].update(q)
            depths[a]=z[...,0].double()
            pics[a]=pic
        ids=light.angular(K[0],torch.linalg.inv(V)[:,:3,:3],480,640)
        for a,(pair,table)in models.items():
            left,right=projected(pair,V,K[0],480,640,lost)
            depth,x=join(left,right,"mix_rgb")
            assert torch.equal(depth,depths["mass" if a=="mass"else "odds"])
            if table is not None:
                m=light.mass(left,right)
                m[lost]=0.
                x=light.apply(x,m,ids,table)
            pics[a]=(255.*x).clamp(0.,255.).byte()
        for a,pic in pics.items():
            pred=pic.float().permute(0,3,1,2).contiguous()
            sq=(ref-pred).square().sum(1)
            colours[a].update(dict(sse=sq.sum(dtype=torch.double),valid_sse=(sq*valid).sum(dtype=torch.double),
                ssim=ssim(ref/255.,pred/255.).sum(),lpips=cnn(ref/127.5-1.,pred/127.5-1.).double().sum()))
        count+=len(batch)
    out=[]
    for a,obs in colours.items():
        for m in READERS:
            g=geo["odds"if a in ("vector","context")else a,m]
            out.append(dict(scene=s,width=w,pose=pose,arm=a,reader=m,views=count,
                        **{k:int(v) for k,v in g.items()},sse=int(obs["sse"]),valid_sse=int(obs["valid_sse"]),
                        psnr=10.*math.log10(3*480*640*count*255**2/int(obs["sse"])),
                        known_psnr=10.*math.log10(3*int(g["valid"])*255**2/int(obs["valid_sse"])),
                        ssim=float(obs["ssim"])/count,lpips=float(obs["lpips"])/count))
    if publish:
        save("v9_pose_read_"+name,out)
    print(s,pose,w,count,len(out),flush=True)
    return out


def queue():
    assert (ROOT/"receipts/v9_shifts.exit").read_text().strip()=="0"
    jobs={}
    for s,pose,w in TASKS:
        label=tag(s,pose,w)
        jobs["build_"+label]=(set(),"v9_repose",["build",s,pose,str(w)],
                [f"v9/repose/{label}/{a}.bin"for a in OWN]+[
                f"v9/repose/{label}/record.json",f"results/v9_pose_write_{label}.csv"])
        jobs["external_"+label]=(set(),"v9_repose",["go",s,pose,str(w)],
                [f"v9/repose/external/{label}/receipt.json",f"results/v9_pose_go_{label}.csv"])
    deps=set(jobs)
    for s,pose,w in TASKS:
        label=tag(s,pose,w)
        jobs["grade_"+label]=(deps,"v9_repose",["grade",s,pose,str(w)],[f"results/v9_pose_read_{label}.csv"])
    run("v9_repose",jobs,3)
    for k in ("write","go","read"):
        save("v9_pose_"+k,[r for args in TASKS for r in read(ROOT/f"results/v9_pose_{k}_{tag(*args)}.csv")])


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)==1:
        queue()
    else:
        _,op,s,pose,w=sys.argv
        assert (s,pose,int(w))in TASKS
        {"build":make,"go":external,"grade":grade}[op](s,pose,int(w))
