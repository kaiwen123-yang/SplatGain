"""Registered object patches for camera recovery and competing occupancy explanations.

Map features and training supervision are separate files. The held split has
neither write labels nor access to its query images before evaluation.
"""
import json
import os
import sys
from functools import lru_cache
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from experiments.v7_map import ROOT,run,atomic,sha,setup,emit,read
from experiments.v7_scanbank import HERE,STORE,source,evidence,sealed,data,SPLITS
from experiments.v5_summary import verify_group
from experiments.v7_flow import edges
from splatgain.v7_service import pose_features
from splatgain.v7_windows import extract,split,select,WINDOWS,render
from splatgain.v7_peel import observe
from splatgain.v7_patch import witness
from splatgain.v7_replenish import camera
from splatgain.v7_bounds import combined

DEST=HERE/"bundles"
KINDS=("real","motion","mixed")
NAMES=tuple((s,v) for s in data.TRAIN for v in KINDS)
FEATURES=("features","views","image","legal","match","id","J","L","A","B","obs","before",
       "available","known","resid","main","ed","opacity","depth","layers","proposal","measured","px")


def modify(s,v,T,g):
    if v=="real":
        return T,g,np.zeros((len(T),6),"f")
    assert s in data.TRAIN
    j=NAMES.index((s,v))
    rng=np.random.default_rng(363251+j*29)
    strength=rng.uniform(.15,.65,(len(T),1))
    bias=rng.normal(size=(len(T),6))*strength*(rng.random((len(T),1))<.72)
    bias[0]=0.
    U=T.copy()
    U[:,:3,3]+=.02*bias[:,:3]
    U[:,:3,:3]=Rotation.from_rotvec(.01*bias[:,3:]).as_matrix()@T[:,:3,:3]
    if v=="mixed":
        x=g[:,:3].cpu().numpy()
        cell=.035+rng.uniform(0.,.085)
        coord=np.floor((x+rng.random(3))/cell)
        _,inv=np.unique(coord,axis=0,return_inverse=True)
        inv=inv.reshape(-1)
        select=rng.random(inv.max()+1)
        keep=select[inv]>.16
        motion=(select>.16)&(select<.38)
        shifts=rng.normal(0.,.024,(len(select),3))*motion[:,None]
        g=g.clone()
        g[:,:3]+=g.new_tensor(shifts[inv])
        g=g[torch.tensor(keep,device=g.device)]
    return U,g,(-bias).astype("f")


def references(s):
    # Reach only the 18 train-write references. No test-time loading branch.
    if s not in data.TRAIN:
        raise ValueError("no supervision on held-out objects")
    rec=json.loads((STORE/s/"manifest.json").read_text())
    data.validate(s,rec)
    zs=[];objs=[]
    def get(f,k):
        name=f[k]
        path=STORE/name
        assert sha(path)==rec["hashes"][name]
        image=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        assert image is not None and image.shape[:2]==(480,640)
        return image
    for t in rec["frames"]:
        if t["role"]!="map":
            continue
        dep=get(t,"reference")
        obj=get(t,"mask")
        if obj.ndim==3:
            assert np.array_equal(obj[:,:,0],obj[:,:,1])and np.array_equal(obj[:,:,0],obj[:,:,2])
            obj=obj[:,:,0]
        assert dep.dtype==np.uint16 and np.isin(obj,(0,255)).all()
        zs.append(dep.astype("f")/256.)
        objs.append(obj>0)
    assert len(zs)==len(objs)==18
    return torch.tensor(np.stack(zs),device="cuda"),torch.tensor(np.stack(objs),device="cuda")


def ray_cost(z,a,y):
    e=(z-y).abs()
    return .45*e.clamp_max(.5)+.9*e.clamp_max(.10)+.20*(a<.50)+.04*torch.relu(.65-a)


def clearances(ref,mask):
    profile=torch.zeros_like(mask)
    flanks=torch.zeros_like(mask)
    for axis in (1,2):
        for r in (3,7):
            # The 4-pixel margin in patch selection does not by itself cover r=7.
            first=ref.roll(r,axis)
            second=ref.roll(-r,axis)
            ok=mask&~mask.roll(r,axis)&~mask.roll(-r,axis)
            ok&=(first>ref+.1)&(second>ref+.1)&(first<=8.)&(second<=8.)&(ref>=.3)
            ok.narrow(axis,0,r).fill_(False)
            ok.narrow(axis,ref.size(axis)-r,r).fill_(False)
            profile|=ok
            flanks|=ok.roll(r,axis)|ok.roll(-r,axis)
    return profile,flanks


def instructor(s,g,k,T,b):
    z,obj=references(s)
    ix=b["px"]
    y=select(z,ix)
    is_object=select(obj,ix)
    center,flanks=clearances(z,obj)
    ridge=select(center,ix)
    sides=select(flanks,ix)
    valid=(y>=.3)&(y<=8.)
    Fm=b["proposal"][...,0]
    Rm=b["proposal"][...,1]
    measured=b["measured"]
    fg=(Fm>.25)&((Fm-y).abs()<.085)
    bg=(Rm>Fm+.10)&((Rm-y).abs()<.085)
    reliable=valid&(b["proposal"][...,8]>.5)&(fg^bg)
    tau,F,B,R=b["layers"].unbind(-1)
    predicted=b["ed"]
    opacity=b["opacity"]
    original=ray_cost(predicted,opacity,y)
    # Re-render exactly the same (possibly damaged) map in the unperturbed write camera.
    K,V=camera(k,T,g)
    pose=[]
    for j in range(0,len(T),4):
        sl=slice(j,j+4)
        I,a,_=render(g,V[sl],K,*z.shape[1:])
        pose.append(ray_cost(select(I[...,3],ix[sl]),select(a[...,0],ix[sl]),y[sl]))
    camera_cost=torch.cat(pose)
    # Counterfactual optical interventions on this pixel; never shown to the predictor.
    z1,a1=combined(tau.clamp_max(.07),F,B,R)
    clear=ray_cost(z1,a1,y)
    clear=torch.where((F>0)&(R>F)&(B>.50)&(Rm>0),clear,original)
    def cover(p,enabled):
        # Add a near sample before this ray, preserving the entire existing suffix.
        a=.72+.28*opacity
        dep=(.72*p+.28*opacity*predicted)/a
        return torch.where(enabled,ray_cost(dep,a,y),original)
    nearer=torch.minimum(cover(Fm,(Fm>.30)&(Fm<=predicted+.05)&(b["proposal"][...,2]>=2)),
                cover(measured,(measured>=.3)&(measured<=8)&((predicted>=measured-.03)|(opacity<.5))))
    # A background birth replaces none of the existing foreground.
    B1=.75+.25*B
    z2,a2=combined(tau,F,B1,(.75*Rm+.25*B*R)/B1)
    rear=torch.where((Rm>0)&(b["proposal"][...,3]>=2),ray_cost(z2,a2,y),original)
    add=torch.minimum(nearer,rear)
    costs=torch.stack([original,camera_cost,clear,add],-1)
    effect=(original[...,None]-costs)
    delta,which=effect.max(-1)
    stable=(original<.025)&(delta<.01)
    eligible=valid&((delta>.012)|stable)
    target=torch.where(eligible,torch.where(stable,0,which),-1)
    weight=valid*(1.+1.5*is_object+3.*ridge+2.*sides)
    truth=dict(cause=target,utility=effect,valid=valid,weight=weight,open=bg,identifiable=reliable,
              reference=y,ridge=ridge,flank=sides,object=is_object)
    return truth


def dump(file,record):
    values={k:(v.half()if v.dtype==torch.float32 else v).cpu().contiguous()for k,v in record.items()}
    assert all(torch.isfinite(p).all()for p in values.values())
    torch.save(values,file.with_suffix(".part"))
    file.with_suffix(".part").replace(file)
    return sha(file)


@torch.inference_mode()
def generate(s,v):
    assert (s,v)in NAMES or (s in data.HELD and v=="real")
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    d=DEST/s/v
    d.mkdir(exist_ok=True,parents=True)
    c,z,k,T,_=source(s)
    field=sealed(s,"field.pt")
    g=torch.load(field,map_location="cuda",weights_only=True)
    U,h,goal=modify(s,v,T,g)
    if v=="real":
        raw,a=evidence(s)
        obs=raw.float()
        aux=obs.new_zeros(*obs.shape[:-1],8)
        aux[obs[...,9]>.5]=a.float()
    else:
        rgb=torch.tensor(c,device="cuda").contiguous()
        dep=torch.tensor(z.astype("f")/5000.,device="cuda")
        obs=observe(rgb,dep,k,U,h,maximum=14).half().float()
        aux=witness(rgb.float()/255.,dep,k,U,obs).half().float()
    b=extract(c,z,k,U,h,obs,aux)
    assert set(b)==set(FEATURES)
    motion=pose_features(U,edges(c,z,k))
    packed=split(b)
    packed["motion"]=torch.tensor(motion,device="cuda")
    observation=dump(d/"observed.pt",packed)
    sup="none"
    status={}
    if s in data.TRAIN:
        target=instructor(s,h,k,T,b)
        labels=split(target)
        labels["goal"]=torch.tensor(goal,device="cuda")
        sup=dump(d/"teacher.pt",labels)
        status={f"class{i}":int((target["cause"]==i).sum())for i in range(4)}
        status.update(fore=int((~target["open"]&target["identifiable"]).sum()),
                      back=int((target["open"]&target["identifiable"]).sum()),
                      center=int(target["ridge"].sum()),sides=int(target["flank"].sum()))
    row=dict(scene=s,variant=v,writes=len(T),windows=WINDOWS,points=len(h),tokens=b["px"].numel(),
             legal=int(b["legal"].sum()),hits=int(b["match"].sum()),source=sha(field),
             observed=observation,teacher=sup,**status)
    atomic(d/"seal.json",row)
    print(s,v,row["tokens"],row["legal"],status)


@lru_cache(maxsize=96)
def files(scene,v,training):
    path=DEST/scene/v
    meta=json.loads((path/"seal.json").read_text())
    assert (meta["scene"],meta["variant"])==(scene,v)
    if training and scene not in data.TRAIN:
        raise ValueError("held objects cannot train models")
    def load(name,key):
        f=path/name
        assert sha(f)==meta[key]
        return torch.load(f,map_location="cpu",mmap=True,weights_only=True)
    inputs=load("observed.pt","observed")
    assert set(inputs)==set(FEATURES)|{"motion"}
    teacher=load("teacher.pt","teacher")if training else None
    return inputs,teacher


def block(s,v,i,training=False):
    b,y=files(s,v,training)
    def copy(x,key):
        return {name:(t if name==key else t[i]).to(device="cuda",non_blocking=True).float()
                if t.dtype==torch.float16 else (t if name==key else t[i]).to(device="cuda",non_blocking=True)
                for name,t in x.items()}
    inputs=copy(b,"motion")
    inputs["g"]=inputs["features"].new_empty(inputs["id"].numel(),0)
    _,inputs["id"]=torch.unique(inputs["id"],return_inverse=True)
    return inputs,copy(y,"goal")if training else None


def queue(split_name):
    verify_group(ROOT,"object_"+split_name,48 if split_name=="train"else 3*len(data.AVAILABLE))
    samples=NAMES if split_name=="train"else [(k,"real")for k in data.AVAILABLE]
    names={}
    for i in range(6):
        tasks=samples[i::6]
        names[str(i)]=(set(),"v7_windows",[split_name,str(i)],[f"object_study/bundles/{s}/{v}/seal.json"for s,v in tasks])
    run("windows_"+split_name,names,6)
    emit.save("windows_"+split_name,[json.loads((DEST/s/v/"seal.json").read_text())for s,v in samples])


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    name=sys.argv[1]
    assert name in SPLITS
    if len(sys.argv)==2:
        queue(name)
    else:
        samples=NAMES if name=="train"else [(k,"real")for k in data.AVAILABLE]
        for s,v in samples[int(sys.argv[2])::6]:
            generate(s,v)
