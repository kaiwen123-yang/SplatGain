"""Training-only TUM interventions. No official queries or motion capture enter these examples."""
from hashlib import sha256
from pathlib import Path
import time
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from experiments.v3ba_cases import ROOT,OUT,signature,lib,read,publish,digest
from experiments.v3ah_examples import IN,LABEL,TRAIN,PER,OUT as PREV,stored,load
from experiments.v3ao_joint import observe,Matches,solution
from splatgain.v3ba_scene import Map,ownership,describe,constellation
from splatgain.v3af_shape import warp
from splatgain.v3w_dense import pack
from splatgain.v3w_field import make
from splatgain.v3x_map import filtration
from splatgain.v3x_compact import pack as encode,unpack

LIVE=tuple(IN)
HIDDEN=(11,15,17,23)
VARIANTS=("static","withdraw","insert","relocate")
N=PER*len(TRAIN)*2
assert not set(LIVE)&set(HIDDEN) and set(HIDDEN)<=set(LABEL)


def source_code():
    parent=Path(__file__).resolve()
    files=[parent,parent.parent/"v3ao_joint.py"]
    files.extend(parent.parents[1]/"src/splatgain"/(name+".py") for name in
                 ("v3ao_registration","v3af_shape","v3w_dense","v3w_field","v3x_map"))
    return sha256((signature()+"".join(digest(f) for f in files)).encode()).hexdigest()


def insert(surface,pose,K,plate):
    """An opaque textured rectangle in 3-D. Only the nearest visible surface changes."""
    z,color=surface
    if plate is None:
        return 0
    frame,d,mid,w,h,pigment=plate
    T=np.linalg.solve(frame,pose)
    y,x=np.mgrid[:120,:160]
    rays=np.stack(((x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(y)),axis=2)
    beam=rays@T[:3,:3].T
    u=(d-T[2,3])/np.where(abs(beam[:,:,2])>1.e-6,beam[:,:,2],np.inf)
    a=beam[:,:,0]*u+T[0,3]
    b=beam[:,:,1]*u+T[1,3]
    mask=(abs(a-mid[0])<=w/2.)&(abs(b-mid[1])<=h/2.)&(u>=.3)&(u<=8.)&((z==0.)|(u<z))
    stripes=(np.floor(a/.032)+np.floor(b/.046))%2.
    z[mask]=np.rint(5000*u[mask])/5000.
    color[mask]=(pigment[None]+22.*stripes[mask,None])/255.
    return int(mask.sum())


def props(variant,T,z,rng):
    if variant=="static":
        return None,None
    avail=z[6][z[6]>0.]
    assert len(avail)>0
    d=np.clip(.64*np.median(avail),.55,2.65)
    sign=rng.choice([-1.,1.])
    y=rng.uniform(-.1,.1)*d
    dx=rng.uniform(.12,.24)*d
    w=rng.uniform(.07,.26)*d
    h=rng.uniform(.15,.41)*d
    pigment=rng.integers(24,212,3)
    old=(T[6],d,(-sign*dx,y),w,h,pigment)
    new=(T[6],d,(sign*dx,y),w,h,pigment)
    return (old if variant in ("withdraw","relocate") else None,
            new if variant in ("insert","relocate") else None)


def extract(z,c,T,K):
    data=pack(torch.from_numpy(z).float(),torch.from_numpy(c).float(),torch.from_numpy(T).float(),
              torch.from_numpy(K).float())
    field,stats=make(data,None,stride=4,batch=6)
    field[:,7:11]*=filtration(data,field,stats[:,6].long().numpy(),4)
    assert len(ownership(z))==len(field)
    return field.numpy()


def propose(z,c,T,K):
    def sensor(i):
        rgb=np.rint(c[i]*255.).astype("u1")
        image=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        d=z[i].astype("f")
        lo=cv2.erode(d,None)
        flat=(lo>0.)&((cv2.dilate(d,None)-lo)<.05+.008*d**2)
        return image,d,flat
    old=[sensor(i) for i in range(6)]
    pairs=[]
    for j in range(6,12):
        current=sensor(j)
        dist=np.linalg.norm(T[:6,:3,3]-T[j,:3,3],axis=1)+1.5*(1.-T[:6,:3,2]@T[j,:3,2])
        for i in np.argsort(dist,kind="stable")[:3]:
            if dist[i]>1.25:
                continue
            rec=observe(current,old[i],T[j],T[i],K)
            if rec is not None:
                pairs.append((*rec,np.full(len(rec[0]),j-6)))
    records=Matches(*(np.concatenate(cols) for cols in zip(*pairs,strict=True))) if pairs else Matches(
        *[np.empty((0,3)) for _ in range(4)],np.empty(0),np.empty(0,int))
    use=records.take(records.frame%3!=1)
    rigid=solution(use,shared=False)
    profiled=solution(use,shared=True)
    hypotheses=[]
    for update in (np.eye(4),rigid,profiled,*constellation(profiled,(.5,1.5))):
        t=T.copy()
        t[6:]=update@T[6:]
        hypotheses.append(t)
    return np.stack(hypotheses),len(use.frame)


def labels(data,start,actual,K,plate):
    held=[start+i for i in HIDDEN]
    T=data.T[held].numpy().astype("d")
    z=data.depth[held].numpy().reshape(4,120,160).copy()
    c=data.rgb[held].numpy().reshape(4,120,160,3).copy()
    for k in range(4):
        insert((z[k],c[k]),T[k],K,plate)
    teacher=[]
    for target in actual[6:]:
        distance=np.linalg.norm(T[:,:3,3]-target[:3,3],axis=1)+1.5*(1.-T[:,:3,2]@target[:3,2])
        relevant=np.argsort(distance,kind="stable")[:2]
        warped=np.stack([warp(z[j],np.linalg.solve(target,T[j]),K) for j in relevant])
        # Use the nearer viewpoint first. Holes may be filled by the second.
        depth=np.where(warped[0]>0.,warped[0],warped[1])
        teacher.append(depth)
    return np.stack(teacher)


def generated(data,row,j):
    first=int(row["first"])
    use=[first+i for i in LIVE]
    assert not set(use).intersection(first+i for i in HIDDEN)
    z=data.depth[use].numpy().reshape(12,120,160).copy()
    c=data.rgb[use].numpy().reshape(12,120,160,3).copy()
    camera=data.T[use].numpy().astype("d")
    K=data.K.numpy().astype("d")
    rng=np.random.default_rng([155,j,TRAIN.index(row["scene"])])
    variant=VARIANTS[j%4]
    past,present=props(variant,camera,z,rng)
    counts=[insert((z[k],c[k]),camera[k],K,past if k<6 else present) for k in range(12)]
    bank=np.concatenate((ownership(z[:6]),ownership(z[6:],6)))
    earlier=extract(z[:6],c[:6],camera[:6],K)
    direction=rng.normal(size=3)
    direction[2]*=.4
    direction/=np.linalg.norm(direction)
    axis=rng.normal(size=3)
    axis/=np.linalg.norm(axis)
    angle=rng.uniform(.007,.023)
    extent=.03 if j%8<4 else .06
    about=camera[6,:3,3]
    for noise in (0,1):
        initial=camera.copy()
        transform=np.eye(4)
        if noise:
            rot=Rotation.from_rotvec(axis*angle).as_matrix()
            transform[:3,:3]=rot
            transform[:3,3]=about+extent*direction-rot@about
            initial[6:]=transform@camera[6:]
        recent=extract(z[6:],c[6:],initial[6:],K)
        g=unpack(encode(np.concatenate((earlier,recent))))
        scene=Map(g,len(earlier),bank,K,initial,6)
        options,amount=propose(z,c,initial,K)
        # No target image, intervention or source truth is passed into the sensor table.
        observed,meta,_=describe(lib,scene,options,z[6:])
        fingerprint=sha256(b"".join(a.tobytes() for a in observed.values())).hexdigest()
        # Only after all inputs are frozen do we let the hidden training targets enter.
        targets=labels(data,first,camera,K,present)
        from splatgain.v3ba_scene import screening,signals
        values=[]
        for r,T in zip(meta,options,strict=True):
            q=scene.move(T)
            _,eligible,_=screening(lib,scene,q,T,z[6:])
            assert int(eligible.sum())==r["eligible"]
            value,norm=signals(lib,scene,q,camera,targets,eligible,training_target=True)
            values.append(value)
        teacher=np.stack(values).astype("f")
        weight=(norm/norm.sum()).astype("f")
        # This is the known perturbation of the estimated training path, never motion capture.
        origins=options[:,6:,:3,3]
        displacement=np.linalg.norm(origins-camera[6:,:3,3],axis=2)
        axis_error=np.linalg.norm(options[:,6:,:3,2]-camera[6:,:3,2],axis=2)
        penalty=np.hypot(displacement,.7*axis_error).mean(1).astype("f")
        assert teacher.shape==(5,6*192,4) and np.isfinite(teacher).all() and norm.sum()>0.
        row_=dict(scene=row["scene"],example=j,first=first,change=variant,noise=noise,
                  synthetic_old=sum(counts[:6]),synthetic_new=sum(counts[6:]),base_mm=extent*noise*1000.,
                  matches=amount,sensor=row["sensor"],track=row["track"],input=fingerprint,
                  old=len(earlier),recent=len(recent),target_sites=int((norm>0.).sum()),
                  initial_error_mm=float(1000*penalty[0]),best_error_mm=float(1000*penalty.min()))
        yield row_,dict(**observed,target=teacher,coverage=weight,displacement=penalty)


def destination(row):
    return ROOT/"training"/row["scene"]/f"{int(row['example']):03d}_{row['noise']}.pt"


def build(s,limit=PER):
    data,identity=load("smooth",s,device="cpu")
    inputs=[q for q in read(PREV/"examples.csv") if q["scene"]==s]
    assert len(inputs)==PER
    folder=ROOT/"training"/s
    folder.mkdir(parents=True,exist_ok=True)
    code=source_code()
    for j,q in enumerate(inputs[:limit]):
        assert identity["track"]==q["track"] and identity["sensor"]==q["sensor"]
        start=time.monotonic()
        receipt=folder/f"{j:03d}.csv"
        if receipt.exists():
            runs=read(receipt)
            assert all(r["code"]==code and r["sha"]==digest(destination(r)) for r in runs)
            continue
        result=[]
        for row,task in generated(data,q,j):
            path=destination(row)
            stored(path,{k:torch.from_numpy(v) for k,v in task.items()})
            result.append(dict(**row,code=code,sha=digest(path),bytes=path.stat().st_size))
        publish(folder,f"{j:03d}",result)
        if j%4==0:
            print("train",s,j,round(time.monotonic()-start,2),[q["best_error_mm"] for q in result],flush=True)


def audit():
    rows=[]
    code=source_code()
    for s in TRAIN:
        for j in range(PER):
            pair=read(ROOT/"training"/s/f"{j:03d}.csv")
            assert [int(q["noise"]) for q in pair]==[0,1]
            for q in pair:
                assert q["code"]==code and q["sha"]==digest(destination(q))
                assert int(q["example"])==j and q["scene"]==s and q["change"]==VARIANTS[j%4]
                assert int(q["target_sites"])>0
            rows.extend(pair)
    assert len(rows)==N
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"training",rows)
    print("verified",len(rows),"training conditions",flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=="audit":
        audit()
    else:
        assert sys.argv[1] in TRAIN
        build(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else PER)
