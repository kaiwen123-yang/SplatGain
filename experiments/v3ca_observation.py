"""Offline visibility diagnostics, never used to generate or rank a map.

The target is a *registered object center and both exterior samples*. Multiple
directions at one center never increase its weight. Surface correspondence is
assisted by the reference; a successful observation is not an online decision.
"""
from pathlib import Path
import os
import sys
import cv2
import numpy as np
from experiments.v3bx_input import (SCENES, SCALES, load, sensor_image, relative, low,
                                     where, read, publish)
from splatgain.v3af_shape import triples, scaled
from splatgain.v3z_edges import valid

ROOT=Path(os.environ["SG_RUN"]) if "SG_RUN" in os.environ else None
RULES=("native","subsample")
POSES=("given","updated")
STATS=("center_any","all_mixed","joint_depth","strict_shape","loose_shape","strict_2cm","two_frames","depth_shape","both_sides")


def object_test(z,mask,r):
    t=triples(z,r)
    m=mask.ravel()
    middle=t.pivots[t.centers]
    selected=m[middle] & ~m[middle+t.steps] & ~m[middle-t.steps]
    ids=middle[selected,None]+t.steps[selected,None]*np.arange(-1,2)
    root,links=np.unique(ids[:,1],return_inverse=True)
    return ids,links,len(root),z.ravel()[ids]


def link_result(links,n,flags):
    out=np.zeros(n,bool)
    out[links[flags]]=True
    return out


def check_edges(reference,value):
    correct=valid(value)&(abs(reference-value)<=.10)
    shape=(value[:,[0,2]]>value[:,1,None]+.1000001).all(1)
    return correct.all(1)&shape


def lifted(ids,ref,K,T,width):
    yy,xx=np.divmod(ids,width)
    ray=np.stack((xx,yy,np.ones_like(xx)),2)@np.linalg.inv(K).T
    return (ray*ref[:,:,None])@T[:3,:3].T+T[:3,3]


def source(points,img,K,T,camera,target,columns,width):
    """Reproject using one source, then back into the query. No warp interpolation."""
    local=(points-T[:3,3])@T[:3,:3]
    view=local@K.T
    x,y=np.moveaxis(np.floor(view[:,:,:2]/np.maximum(.1,view[:,:,2:])+.5).astype("i8"),-1,0)
    h,w=img.shape
    possible=valid(local[:,:,2])&(x>=0)&(x<w)&(y>=0)&(y<h)
    z=np.where(possible,img[np.clip(y,0,h-1),np.clip(x,0,w-1)],0.)
    ray=np.stack((x,y,np.ones_like(x)),2)@np.linalg.inv(K).T
    world=(ray*z[:,:,None])@T[:3,:3].T+T[:3,3]
    dest=(world-camera[:3,3])@camera[:3,:3]
    projection=dest@target.T
    uv=projection[:,:,:2]/np.maximum(.1,dest[:,:,2:])
    pixel=np.stack((columns%width,columns//width),2)
    error=np.abs(pixel-uv).max(2)
    in_range=possible&valid(z)&valid(dest[:,:,2])
    distinct=((x[:,0]!=x[:,1])|(y[:,0]!=y[:,1]))&((x[:,1]!=x[:,2])|(y[:,1]!=y[:,2]))
    distinct&=((x[:,0]!=x[:,2])|(y[:,0]!=y[:,2]))
    return np.where(in_range,dest[:,:,2],0.),error,distinct


def probes(ref,ids,links,n,K,T,images,intrinsic,poses):
    if not len(images):
        raise ValueError("no source frames")
    number=len(ids)
    target=ref.ravel()[ids]
    points=lifted(ids,target,K,T,ref.shape[1])
    counts=np.zeros((number,3),int)
    evidence=np.zeros(number,int)
    possible=np.zeros(number,int)
    strict=np.zeros(number,int)
    loose=np.zeros(number,int)
    three=np.zeros(number,int)
    back=np.zeros(number,int)
    for img,pose in zip(images,poses,strict=True):
        z,err,unique=source(points,img,intrinsic,pose,T,K,ids,ref.shape[1])
        correct=valid(z)&(abs(z-target)<=.10)
        accurate=correct&(err<=.75)
        exact=check_edges(target,z)&unique
        counts+=accurate
        three+=exact
        evidence+=exact&(err<=.75).all(1)
        strict+=exact&(err<=.75).all(1)&(abs(z-target)<=.02).all(1)
        loose+=exact&(err<=2.25).all(1)
        possible+=correct.all(1)
        back+=(accurate[:,0]&accurate[:,2])
    flags=(counts[:,1]>0, (counts>0).all(1), possible>0, evidence>0, loose>0,
           strict>0, evidence>=2, three>0, back>0)
    values={k:int(link_result(links,n,a).sum()) for k,a in zip(STATS,flags,strict=True)}
    assert values["strict_2cm"]<=values["strict_shape"]<=values["loose_shape"]<=values["depth_shape"]<=values["joint_depth"]
    assert values["two_frames"]<=values["strict_shape"]<=values["all_mixed"]<=values["center_any"]<=n
    return values


def evaluate(s,m):
    assert s in SCENES[1:] and m in SCALES
    base=ROOT/"results/v3bx"
    from experiments.v3ad_sensor import digest
    src,frames=load(s)
    loc=where(s,m)
    meta,=[r for r in read(base/"maps.csv") if (r["scene"],r["mode"],r["arm"])==(s,m,"au4")]
    K=np.asarray(frames[0]["K"])
    seq=[r for r in frames if r["role"]=="map"]
    full=[sensor_image(src,r["depth"]).astype("d")/1000. for r in seq]
    reduced=[sensor_image_small(loc/"mav0/depth0/data"/r["filename"]) for r in read(loc/"mav0/depth0/data.csv")]
    assert int(meta["writes"])==len(full)==len(reduced)
    for a,b in zip(full,reduced,strict=True):
        d=a[1::4,1::4]
        assert np.allclose(np.where(valid(d),d,0.),b)
    reference=np.stack([relative(seq[0]["T_wc"],r["T_wc"],SCALES[m]) for r in seq])
    path=loc/"au4/return/poses.f32"
    assert digest(path)==meta["pose_sha"]
    poses=np.fromfile(path,"<f4").reshape(-1,4,4).astype("d")
    samples=[]
    direct=[]
    for i,r in enumerate(frames):
        if r["role"]!="query":
            continue
        ref=sensor_image(src,r["reference"]).astype("d")/256.
        mask=cv2.imread(str(src/r["mask"]),-1)
        if mask.ndim==3:
            mask=mask[:,:,0]
        T=relative(seq[0]["T_wc"],r["T_wc"],SCALES[m])
        sensor=None
        if s not in ("meeting","office"):
            sensor=sensor_image(src,r["reference"].replace("ground_truth_depth","depth")).astype("d")/1000.
        for r0 in (3,7):
            ids,links,n,target=object_test(ref,mask!=0,r0)
            def test(z):
                return int(link_result(links,n,check_edges(target,z.ravel()[ids])).sum())
            held="" if sensor is None else test(sensor)
            assert test(ref)==n
            direct.append(dict(scene=s,mode=m,index=i,radius=r0,n=n,lines=len(ids),
                    held_sensor=held,ref_subsample=test(scaled(ref,4,1)),ref_half=test(scaled(ref,2,1))))
            for tag,seqshots,intr in (("native",full,K),("subsample",reduced,low(K))):
                for name,used in (("given",reference),("updated",poses)):
                    val=probes(ref,ids,links,n,K,T,seqshots,intr,used) if n else {k:0 for k in STATS}
                    samples.append(dict(scene=s,mode=m,index=i,radius=r0,n=n,method=tag,poses=name,**val))
    for radius in (3,7):
        n=sum(q["n"] for q in direct if q["radius"]==radius)
        r,=[r for r in read(base/"scores.csv") if (r["scene"],r["mode"],r["arm"])==(s,m,"au4")]
        assert n==int(r[f"object_r{radius}_count"])
    d=ROOT/"surface_sources"/s/m
    d.mkdir(exist_ok=True,parents=True)
    publish(d,"held",direct)
    publish(d,"probes",samples)
    print(s,m,len(direct),len(samples),flush=True)


def sensor_image_small(f):
    d=cv2.imread(str(f),-1)
    assert d.shape==(120,160) and d.dtype==np.uint16
    return d.astype("d")/5000.


def collect():
    held,probes_all=[],[]
    for s in SCENES[1:]:
        for m in SCALES:
            d=ROOT/"surface_sources"/s/m
            held+=read(d/"held.csv")
            probes_all+=read(d/"probes.csv")
    assert len(held)==216 and len(probes_all)==864
    out=ROOT/"results/v3ca"
    out.mkdir(exist_ok=True,parents=True)
    publish(out,"held",held)
    publish(out,"sources",probes_all)
    totals=[]
    for mode in SCALES:
        for r in ("3","7"):
            for a in RULES:
                for p in POSES:
                    group=[q for q in probes_all if (q["mode"],q["radius"],q["method"],q["poses"])==(mode,r,a,p)]
                    assert len(group)==36
                    totals.append(dict(mode=mode,radius=r,method=a,poses=p,views=len(group),
                              **{k:sum(int(q[k]) for q in group) for k in ("n",*STATS)}))
    publish(out,"summary",totals)
    print("verified",len(held),len(probes_all),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    if sys.argv[1]=="collect":
        collect()
    else:
        evaluate(*sys.argv[1:])
