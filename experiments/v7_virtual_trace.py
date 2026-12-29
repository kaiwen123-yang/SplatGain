"""Post-seal visibility analysis, including a quarantined exact-camera diagnostic. No outputs for training."""
import sys
import os
import torch
import numpy as np
from experiments.v7_trace import ROOT,frames,TOTAL,SCENES,run,read,save,test
from experiments.v7_virtual_map import inputs,virtual,setup
from experiments.v5_summary import verify_group
from splatgain.v7_virtual import project,proposals

STAGE="virtual_trace"


def reference(s):
    for i,q,*_ in frames(s):
        for r in TOTAL:
            path=ROOT/"trace"/s/f"{i}_{r}.npz"
            if path.exists():
                with np.load(path)as db:
                    yield i,r,q,db["ix"],db["ref"]


def levels(p,ix,ref,diagonal,seat):
    z=p.reshape(-1,16)[ix]
    raw=z[...,0]
    pair=z[...,2]
    dense=z[...,4]
    rear=z[...,5]
    all_z=np.stack([raw,pair,dense,rear],-1)
    oracle=np.take_along_axis(all_z,np.abs(all_z-ref[...,None]).argmin(-1,keepdims=True),axis=-1)[...,0]
    prior=pair.copy()
    prior[:,[0,2]]=np.where(rear[:,[0,2]]>0.,rear[:,[0,2]],pair[:,[0,2]])
    result=dict(n=len(ix),diagonal=int(diagonal.sum()))
    for tag,depth in (("nearest",raw),("pair",pair),("dense",dense),("alternate",prior),("best",oracle)):
        band,shape=test(depth.astype("d"),ref)
        mask=depth>.0
        good=mask&(abs(depth-ref)<=.10)
        gap=(depth[:,[0,2]]-depth[:,1:2]>.1000001).all(1)&mask.all(1)
        result.update({tag+"_"+k:int(v.sum())for k,v in
            dict(all3=mask.all(1),center=good[:,1],correct=band,shape=shape,front=gap,
                 close_sides=(mask[:,[0,2]]&(depth[:,[0,2]]<ref[:,[0,2]]-.1)),
                 far_center=(mask[:,1]&(depth[:,1]>ref[:,1]+.1))).items()})
        if tag=="pair":
            result.update(axial=int((shape&~diagonal).sum()),ranked=int((shape&seat).sum()))
    return result


def reprojection(q,ix,ref,k,Q,p,r):
    h,w=q.depth.shape
    y,x=np.divmod(ix,w)
    point=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(q.K).T*ref[...,None]
    world=point@q.pose[:3,:3].T+q.pose[:3,3]
    cam=(world[:,None]-Q[None,:,None,:3,3])@Q[None,:,:3,:3]
    z=cam[...,2]
    uv=cam[...,:2]/np.maximum(z[...,None],.01)*k[:2]+k[2:]
    valid=(z>.10)&(uv[...,0]>=-.49)&(uv[...,0]<w-.51)&(uv[...,1]>=-.49)&(uv[...,1]<h-.51)
    valid=valid.all(2)
    u,v=np.rint(uv).astype(int).transpose(3,0,1,2)
    ids=v.clip(0,h-1)*w+u.clip(0,w-1)
    offset=uv[:,:,[0,2]]-uv[:,:,1:2]
    opposed=(offset[:,:,0]*offset[:,:,1]).sum(2)<0.
    near=np.abs(offset).max((2,3))<=r+1.
    distinct=(np.diff(np.sort(ids,-1),axis=2)>0).all(-1)
    local=valid&opposed&near&distinct
    points=p.reshape(len(Q),-1,16)[np.arange(len(Q))[None,:,None],ids]
    options=points[...,[0,2,4,5]]
    diff=np.where(options>0.,abs(options-z[...,None]),np.inf)
    support=(diff.min(-1)<=.1).all(-1)&valid&distinct
    center=(diff[:,:,1].min(-1)<=.1)&valid
    a=points[...,2]
    agree=(np.abs(a-z)<=.10).all(-1)&(a>.0).all(-1)&valid&distinct
    correct=agree&(a[:,:,[0,2]]-a[:,:,1:2]>.1000001).all(-1)
    return {k:int(v.any(1).sum())for k,v in
            dict(in_frame=valid,distinct=distinct&valid,opposed=valid&opposed,local=local,
                 center=center,layer=support,layer_local=support&local,first=agree,
                 three=correct,three_local=correct&local).items()}


@torch.inference_mode()
def collect(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.065)
    c,z,k,T,*_=inputs(s)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device=d.device).contiguous()
    poses=d.new_tensor(T)
    probes=list(reference(s))
    coordinates=[]
    reports=[]
    for when in ("half","quarter","three","raw"):
        Q,p=virtual(when,d,rgb,k,T)
        v=p.cpu().numpy()
        del p
        for i,r,q,ix,ref in probes:
            coordinates.append(dict(scene=s,view=i,radius=r,source=when,n=len(ref),
                                    **reprojection(q,ix,ref,k,Q,v,r)))
        del v
    for i,r,q,ix,ref in probes:
        h,w=d.shape[-2:]
        assert (h,w)==q.depth.shape
        K=np.asarray([[k[0],0,k[2]],[0,k[1],k[3]],[0,0,1.]])
        assert np.allclose(q.K,K,rtol=1.e-5,atol=1.e-5)
        diag=~np.isin(ix[:,1]-ix[:,0],[r,r*w])
        image=project(d,rgb,k,poses,d.new_tensor(q.pose)[None],torch.zeros(1,device=d.device,dtype=torch.long))
        _,sites,*_=proposals(image,"double",r,192)
        seats=set(map(tuple,sites.cpu().tolist()))
        ok=np.array([tuple(t)in seats for t in ix])
        reports.append(dict(scene=s,view=i,radius=r,**levels(image.cpu().numpy(),ix,ref,diag,ok)))
    save(STAGE+"_"+s,reports)
    save("virtual_parallax_"+s,coordinates)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        assert sys.argv[1]in SCENES
        collect(sys.argv[1])
    else:
        verify_group(ROOT,"virtual_map",8)
        verify_group(ROOT,"assay_virtual_map",4)
        run(STAGE,{s:(set(),"v7_virtual_trace",[s],[f"results/{name}_{s}.csv"
             for name in (STAGE,"virtual_parallax")])for s in SCENES},2)
        for name in (STAGE,"virtual_parallax"):
            save(name,[r for s in SCENES for r in read(ROOT/f"results/{name}_{s}.csv")])
