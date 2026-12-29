"""Re-localize from two eligible pre-query depth frames without changing a stored map.

The initial odometry is the frozen offline solution; it is not a causal online trajectory.
The output is sealed before any camera trajectory is evaluated.
"""
import os
import sys
import json
import numpy as np
import torch
from experiments.v7_map import ROOT,setup,source,run,emit,sha,atomic
from experiments.v7_prior_pose import HOME,FOLDS,load,measurements
from experiments.v7_visits import split
from experiments.v7_alignment import local,grid
from experiments.v5_summary import verify_group
from splatgain.v7_alignment_probe import nearest,estimate,support,apply

VERSIONS=("graph","identity","first","second","full","half","double","reverse","shift","turn",
          "earlier","witness","strict","consensus")
STORE=HOME/"relocalized"


def service(T,d,K,src,k,depth,labels):
    h,w=d.shape[-2:]
    # A dense sparse grid with a different phase for checking the update.
    v=torch.arange(h*w,device=d.device).reshape(h,w)
    ids=v[3::8,3::8].flatten()
    xyz=local(d,K,ids)
    valid=(xyz[...,2]>=.30)&(xyz[...,2]<=8.)
    near=[nearest(src,T,labels,i)for i in (0,1)]
    estimates=[estimate(T,xyz,valid,src,k,depth,q)for q in (*near,torch.cat(near,1))]
    return estimates


def confirmation(T,changed,d,K,src,k,depth,labels):
    h,w=d.shape[-2:]
    v=torch.arange(h*w,device=d.device).reshape(h,w)
    ids=v[7::8,7::8].flatten()
    xyz=local(d,K,ids)
    allowed=(xyz[...,2]>=.30)&(xyz[...,2]<=8.)
    difference=[]
    for i in (0,1):
        closest=nearest(src,T,labels,i)
        base=support(T,xyz,allowed,src,k,depth,closest)
        goal=support(changed,xyz,allowed,src,k,depth,closest)
        # Reward measured agreement and charge loss of observed support.
        gain=(goal-base).float()
        difference.append(.20*gain[:,0]+.55*gain[:,1]+gain[:,2])
    return torch.stack(difference,1)


def intervene(X,P,A,previous,aux,K,src,k,depth,labels):
    first,second,both=service(P,previous,K,src,k,depth,labels)
    other=service(A,aux,K,src,k,depth,labels)[2]
    def step(t):
        return apply(P,t)@torch.linalg.inv(P)
    earlier=apply(A,other)@torch.linalg.inv(A)
    gains=confirmation(A,step(both)@A,aux,K,src,k,depth,labels)
    strict=gains.amin(1)>0
    checked=gains.sum(1)>0
    # Compare at the previous camera centre, not at the arbitrary world origin.
    transferred=earlier@P
    residual=(transferred[:,:3,3]-apply(P,both)[:,:3,3]).norm(dim=1)
    agreement=((first[:,:3]-second[:,:3]).norm(dim=1)<.045)&((first[:,3:]-second[:,3:]).norm(dim=1)<.025)
    accept=(residual<.04)&agreement&checked
    shift=both.clone()
    shift[:,3:]=0.
    options=dict(first=first,second=second,full=both,half=both*.5,double=both*2.,reverse=-both,
              shift=shift,turn=both-shift,witness=both*checked[:,None],strict=both*strict[:,None],
              consensus=both*accept[:,None])
    def update(t):
        out=step(t)@X
        return torch.where((t.abs().sum(1)>0)[:,None,None],out,X)
    result={name:update(t)for name,t in options.items()}
    result["earlier"]=earlier@X
    return result


@torch.inference_mode()
def generate(fold):
    setup()
    torch.cuda.set_per_process_memory_fraction(.062)
    s="lap"+str(fold)
    c,z,k,T,g=source(s,"direct")
    device=torch.device("cuda")
    as_t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    src=as_t(T)
    d=as_t(z.astype("f")/5000.).contiguous()
    labels=torch.as_tensor(split(s,len(T)),device=device)
    inputs=load(fold)
    good=inputs["valid"]
    ids=inputs["order"][good]
    assert np.isfinite(inputs["earlier"][good]).all()
    assert np.allclose(k,inputs["K"].ravel()[[0,4,2,5]],atol=1.e-4)
    assert not set(ids)&set(ids-1)and not set(ids)&set(ids-4)
    index=iter(measurements(fold,np.stack([ids-1,ids-4],axis=1).flatten()))
    poses={key:inputs["baseline"].copy()for key in VERSIONS}
    poses["graph"]=inputs["graph"].copy()
    active=np.flatnonzero(good)
    for i in range(0,len(active),12):
        block=active[i:i+12]
        X,P,A=[as_t(inputs[key][block])for key in ("baseline","previous","earlier")]
        q=as_t(np.stack([next(index)for _ in range(2*len(block))]))
        K=as_t(inputs["K"])[None].expand(len(block),-1,-1)
        updates=intervene(X,P,A,q[0::2],q[1::2],K,src,k,d,labels)
        for tag,proposal in updates.items():
            assert proposal.isfinite().all()
            poses[tag][block]=proposal.cpu().numpy()
        if i%96==0:
            print(fold,i+len(block),len(active))
    assert next(index,None)is None
    output=STORE/str(fold)
    output.mkdir(exist_ok=True,parents=True)
    rows=[]
    for name,Q in poses.items():
        assert np.array_equal(np.isfinite(Q),np.isfinite(poses["identity"]))
        norm=np.linalg.norm(Q[good,:3,3]-poses["identity"][good,:3,3],axis=-1)
        relative=Q[good,:3,:3]@poses["identity"][good,:3,:3].transpose(0,2,1)
        from scipy.spatial.transform import Rotation
        angle=Rotation.from_matrix(relative).magnitude()
        rows.append(dict(fold=fold,arm=name,views=len(good),lost=int((~good).sum()),sensors=2*len(ids),
                avg_mm=float(norm.mean()*1000),avg_mrad=float(angle.mean()*1000),
                active=int(((norm+angle)>.00001).sum()),writes=len(T)))
    p=output/"poses.npz"
    with p.with_suffix(".part").open("wb")as f:
        np.savez(f,**poses)
    p.with_suffix(".part").replace(p)
    atomic(output/"seal.json",dict(input=sha(HOME/str(fold)/"camera.npz"),output=sha(p),stats=rows))


def saved(fold):
    root=STORE/str(fold)
    seal=json.loads((root/"seal.json").read_text())
    assert seal["input"]==sha(HOME/str(fold)/"camera.npz") and seal["output"]==sha(root/"poses.npz")
    with np.load(root/"poses.npz",allow_pickle=False)as data:
        assert tuple(data.files)==VERSIONS
        return {k:data[k] for k in VERSIONS}


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        generate(int(sys.argv[1]))
    else:
        verify_group(ROOT,"prior_sensor",3)
        tasks={str(n):(set(),"v7_relocate",[str(n)],[f"prior_frame/relocalized/{n}/"+q
                  for q in ("seal.json","poses.npz")])for n in FOLDS}
        run("pose_service",tasks,2)
        for n in FOLDS:
            saved(n)
        emit.save("pose_service",[r for n in FOLDS for r in json.loads((STORE/str(n)/"seal.json").read_text())["stats"]])
