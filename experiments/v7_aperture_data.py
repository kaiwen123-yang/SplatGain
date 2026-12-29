"""20-object optical attribution, with four internal checks. Disjoint feature and target storage."""
import sys
import os
import json
import torch
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v7_map import ROOT,setup,run,sha,atomic,emit,read
from experiments.v7_owner import TRAIN,VALID
from experiments.v7_windows import references,dump
from experiments.v7_scanbank import HERE,data,source,sealed,evidence
from splatgain.v5_wire import decode
from splatgain.v7_aperture import observe,coefficients
from splatgain.v7_observe import render
from splatgain.v7_replenish import camera

ROOTS=(*TRAIN,*VALID)
assert len(ROOTS)==24 and not set(data.HELD)&set(ROOTS)
DEST=HERE/"apertures"
STAGE="aperture_data"


def perturb(s,T,g):
    """Misregister the old map relative to the local input, thicken or shift it, and remove other cells."""
    rng=np.random.default_rng(743821+919*ROOTS.index(s))
    eps=rng.normal(size=(len(T),6))*rng.uniform(.06,.88,size=(len(T),1))
    eps[rng.random(len(T))<.22]=0.
    U=T.copy()
    U[:,:3,3]+=np.einsum("nij,nj->ni",T[:,:3,:3],eps[:,:3]*.01)
    U[:,:3,:3]=T[:,:3,:3]@Rotation.from_rotvec(eps[:,3:]*.005).as_matrix()
    coords=g[:,:3].cpu().numpy()
    size=rng.uniform(.038,.13)
    loc=np.floor((coords+rng.uniform(-.05,.05,3))/size)
    _,ix=np.unique(loc,axis=0,return_inverse=True)
    ix=ix.ravel()
    roll=rng.random(ix.max()+1)
    change=(roll>.20)&(roll<.54)
    amount=rng.normal(size=(len(roll),3))*rng.uniform(.004,.022)*change[:,None]
    thick=rng.uniform(1.05,2.3,len(roll))*change+1.*(~change)
    scale=rng.uniform(.92,1.72,len(roll))*change+1.*(~change)
    old=g.clone()
    old[:,:3]+=g.new_tensor(amount[ix])
    old[:,10]=1.-(1.-g[:,10]).clamp_min(.001)**g.new_tensor(thick[ix])
    old[:,7:10]*=g.new_tensor(scale[ix,None])
    keep=g.new_tensor(roll[ix]>.20,dtype=torch.bool)
    v=Rotation.from_rotvec(eps[:,3:]*.005).as_matrix()
    inverse=np.c_[-np.einsum("nji,nj->ni",v,eps[:,:3]),-eps[:,3:]]
    return U,old,keep,g.new_tensor(inverse)


def gather(img,px):
    return img.reshape(len(img),-1,*img.shape[3:])[torch.arange(len(img),device=px.device)[:,None,None],px.long()]


def capture(g,k,T,size,px):
    K,V=camera(k,T,g)
    out=[]
    for i in range(0,len(V),3):
        sl=slice(i,i+3)
        image,a,_=render(g,V[sl],K,*size)
        out.append(gather(torch.cat([image,a],-1),px[sl]))
    return torch.cat(out)


def divergence(x,y):
    depth=(x[...,3]-y[...,3]).abs().clamp_max(.5)
    both=torch.minimum(x[...,4],y[...,4])
    color=(x[...,:3]-y[...,:3]).abs().mean(-1)
    return both*depth+.22*(x[...,4]-y[...,4]).abs()+.18*color


def decomposition(cost):
    """Shapley allocation over all eight counterfactual optical costs."""
    p=[]
    for j in (1,2,4):
        u=sum((cost[i|j]-cost[i])*(2. if i in (0,7^j)else 1.)for i in range(8)if not i&j)/6.
        p.append(u)
    phi=torch.stack(p,-1)
    assert (phi.sum(-1)-cost[7]+cost[0]).abs().max()<=3.e-6
    return phi


def teacher(s,observed):
    ref,mask=references(s)
    ids=observed["px"]
    y=gather(ref,ids)
    obj=gather(mask,ids)
    proposals=observed["levels"]
    front=proposals[...,2]
    back=proposals[...,5]
    valid=(y>=.3)&(y<=8.)
    gap=(front>=.3)&(back>front+.1)
    near=(abs(front-y)<=.075)&gap
    rear=(abs(back-y)<=.075)&gap
    label=torch.where(near&~rear,0,torch.where(rear&~near,1,2))
    role=label.masked_fill(~valid,-1)
    fine=torch.zeros_like(mask)
    flanks=torch.zeros_like(mask)
    for dist in (3,7):
        for sy,sx in ((0,dist),(dist,0),(dist,dist),(dist,-dist)):
            def shift(v,direction):
                return v.roll((direction*sy,direction*sx),(1,2))
            hit=mask&(ref>=.3)&(ref<=8.)
            for sign in (-1,1):
                a=shift(ref,sign)
                hit&=(a>ref+.1)&(a<=8.)&~shift(mask,sign)
            if sy:
                hit[:,:abs(sy)]=False
                hit[:,-abs(sy):]=False
            if sx:
                hit[:,:,:abs(sx)]=False
                hit[:,:,-abs(sx):]=False
            fine|=hit
            flanks|=shift(hit,1)|shift(hit,-1)
    return dict(y=y,label=role.int(),object=obj,center=gather(fine,ids),sides=gather(flanks,ids))


@torch.inference_mode()
def generate(s):
    if s not in ROOTS:
        raise ValueError("only training and internal objects may have targets")
    setup()
    torch.cuda.set_per_process_memory_fraction(.068)
    folder=DEST/s
    folder.mkdir(exist_ok=True,parents=True)
    c,z,k,T,_=source(s)
    device="cuda"
    g=torch.tensor(decode(sealed(s,"candidate.sgx").read_bytes()),device=device)
    d=torch.tensor(z.astype("f")/5000.,device=device)
    rgb=torch.tensor(c,device=device).contiguous()
    ev=evidence(s)[0].contiguous()
    sample=observe(d,rgb,ev,k,T,T)
    px=sample["px"]
    size=d.shape[1:]
    U,old,keep,move=perturb(s,T,g)
    files={}
    files["rays"]=dump(folder/"rays.pt",sample)
    def evaluate(field,P,tag):
        x=coefficients(field,k,P,size,px,sample["levels"])
        files[tag]=dump(folder/(tag+".pt"),x)
        return x
    real=evaluate(g,T,"real")
    mixed=evaluate(old[keep],U,"mixed")
    movement=evaluate(g,U,"motion")
    entry=dict(scene=s,split="fit"if s in TRAIN else "internal",candidate=sha(sealed(s,"candidate.sgx")),**files)
    atomic(folder/"inputs.json",entry)
    # Only after full input sealing may the clean counterfactual be used as a target.
    clean=real["render"]
    outcomes={0:clean,7:mixed["render"],1:movement["render"]}
    for i in (2,3,4,5,6):
        field=old if i&2 else g
        P=U if i&1 else T
        outcomes[i]=capture(field[keep]if i&4 else field,k,P,size,px)
    costs=torch.stack([divergence(outcomes[i],clean)for i in range(8)])
    phi=decomposition(costs)
    target=teacher(s,sample)
    target.update(contributions=phi,pose=move,registration=costs[1])
    h=dump(folder/"target.pt",target)
    for key,v in files.items():
        assert sha(folder/(key+".pt"))==v
    label=target["label"]
    stats=dict(samples=px.numel(),foreground=int((label==0).sum()),rear=int((label==1).sum()),
        unknown=int((label==2).sum()),missing=int((label==-1).sum()),
        centers=int(target["center"].sum()),sides=int(target["sides"].sum()),
        near_center=int((target["center"]&(label==0)).sum()),far_side=int((target["sides"]&(label==1)).sum()),
        complete=int(real["trust"].sum()),complete_mixed=int(mixed["trust"].sum()),
        over=int((costs[7]>.006).sum()),peak=torch.cuda.max_memory_allocated())
    choice=phi.argmax(-1)
    for j,key in enumerate(("camera","previous","missing_cell")):
        stats[key]=int(((choice==j)&(costs[7]>.006)).sum())
    atomic(folder/"seal.json",dict(**entry,target=h,**stats))
    print(s,stats)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        generate(sys.argv[1])
    else:
        tasks={s:(set(),"v7_aperture_data",[s],[f"object_study/apertures/{s}/"+k for k in
                   ("inputs.json","seal.json")])for s in ROOTS}
        run(STAGE,tasks,3)
        emit.save(STAGE,[json.loads((DEST/s/"seal.json").read_text())for s in ROOTS])
