"""Out-of-distribution counterfactuals, never evaluate household query frames here."""
import os
import sys
import json
import numpy as np
import torch
import cv2
from scipy.spatial.transform import Rotation
from experiments.v7_map import ROOT,setup,source,sha,atomic,emit,read,run
from experiments.v7_sources import NAMES,source as transfer
from experiments.v7_data import PUBLIC,labels,distort
from experiments.v7_flow import edges
from experiments.v7_profile import get_signals
from experiments.v7_register import reference
from experiments.v7_causes import distances,confusion,outcome
from experiments.v7_train import restore as first,SEEDS
from experiments.v7_anchor import restore as second
from experiments.v7_choice import restore as third
from experiments.v5_summary import verify_group
from splatgain.v7_observe import packet
from splatgain.v7_alternatives import tables

DEST=ROOT/"challenge"
KINDS=("joint","pooled","outer","both")
DATA=PUBLIC+NAMES
VARIANTS=("repeat","drift","echo")
ARMS=tuple(f"{a}_{k}_{j}"for a in ("first","second","third")for k in KINDS for j in SEEDS)+("nochoice","fixed","neutral","mute")


def shifted(T,g,rng,variant):
    if variant=="repeat":
        return distort(T,g,rng,"mix4")
    n=len(T)
    # Correlated blocks, a single signed correction shared by neighbouring frames.
    a=rng.normal(size=(n//3+1,6))
    a[:,3:]*=.38
    a=a[np.arange(n)//3]
    a[0]=0
    a[1::5]*=.1
    a=np.clip(a,-2.,2.)
    U=T.copy()
    U[:,:3,3]+=a[:,:3]*.02
    U[:,:3,:3]=Rotation.from_rotvec(a[:,3:]*.01).as_matrix()@T[:,:3,:3]
    Q=Rotation.random(random_state=rng).as_matrix()
    cell=np.floor(g[:,:3]@Q/rng.uniform(.18,.52,size=3))
    _,index=np.unique(cell,axis=0,return_inverse=True)
    index=index.ravel()
    r=rng.random(index.max()+1)
    stale=r[index]<.31
    drop=(r[index]>.45)&(r[index]<.74)
    v=rng.normal(size=(len(r),3))
    v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-8)
    h=g.copy()
    if variant=="drift":
        # Smaller movements than the original .045--.18 m training regime.
        h[stale,:3]+=(v*rng.uniform(.020,.065,(len(r),1)))[index[stale]]
        return U,-a.astype("f"),(g,h,g[~drop],h[~drop])
    # Stale near-side copies preserve the original surface. The missing class
    # leaves faint ghosts rather than an entirely empty cell.
    copy=g[stale].copy()
    direction=T[:,:,3][:,:3].mean(0)-copy[:,:3]
    toward=direction/np.maximum(np.linalg.norm(direction,axis=1,keepdims=True),1.e-8)
    copy[:,:3]+=(toward+.23*v[index[stale]])*rng.uniform(.04,.14,(len(copy),1))
    copy[:,10]*=.8
    h[drop,10]*=.04
    return U,-a.astype("f"),(g,np.vstack([g,copy]),h,np.vstack([h,copy]))


def generate(s):
    c,z,k,T,g=source(s,"direct")if s in PUBLIC else transfer(s)
    ids=np.unique(np.rint(np.linspace(0,len(T)-1,min(12,len(T)))).astype(int))
    c,z,T=c[ids],z[ids],T[ids]
    e=edges(c,z,k)
    result=[]
    for j,name in enumerate(VARIANTS):
        seed=41057+97*DATA.index(s)+j
        U,x,worlds=shifted(T,g,np.random.default_rng(seed),name)
        b=packet(c,z,k,U,worlds[-1])
        y=labels(b,worlds,T,U,k,z,x)
        measured=reference(c,z,k,U,worlds[-1])
        b["signals"]=torch.tensor(get_signals(U,e,measured),device="cuda")
        b["alternatives"]=tables(b,k,*z.shape[1:]).half().float()
        result.append((s,name,b,y,U,T,torch.tensor(z.astype("f")/5000,device="cuda"),k))
    return result


@torch.inference_mode()
def create(index):
    setup()
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    items=[]
    for s in DATA[index::6]:
        for name,mode,b,sup,U,T,z,k in generate(s):
            p=DEST/mode/name
            p.mkdir(parents=True,exist_ok=True)
            store=lambda data:{key:v.cpu()for key,v in data.items()}
            torch.save((store(b),store(sup),torch.tensor(U),torch.tensor(T),z.cpu(),list(map(float,k))),p/"trial.part")
            (p/"trial.part").replace(p/"trial.pt")
            items.append(dict(scene=s,variant=mode,frames=len(T),legal=int(b["legal"].sum()),
                     samples=int((sup["y"]>=0).sum()),hash=sha(p/"trial.pt")))
            print(s,mode,items[-1]["samples"])
    emit.save(f"challenge_inputs_{index}",items)


def load(index):
    items=[]
    for t in read(ROOT/"results"/f"challenge_inputs_{index}.csv"):
        f=DEST/t["variant"]/t["scene"]/"trial.pt"
        assert sha(f)==t["hash"]
        b,y,U,T,z,k=torch.load(f,weights_only=True,map_location="cuda")
        items.append((t["scene"],t["variant"],b,y,U.cpu().numpy(),T.cpu().numpy(),z,k))
    return items


def models():
    for name,restore in (("first",first),("second",second),("third",third)):
        for k in KINDS:
            for j in SEEDS:
                net,h=restore(k,j)
                yield f"{name}_{k}_{j}",net,"live"
                if (name,k,j)==("third","joint",11):
                    for flag in ARMS[-4:]:
                        yield flag,net,flag
                del net


@torch.inference_mode()
def evaluate(index):
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    samples=load(index)
    rows=[]
    for a,model,flag in models():
        for s,v,b,y,U,T,z,k in samples:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=model(b,flag)
            r=distances(T,U)
            rows.append(dict(scene=s,variant=v,arm=a,before_mm=r["mm"],before_deg=r["deg"],**confusion(out,y),
                             **outcome(out,b,y,U,T,z,k)))
        print(a,len(rows))
    emit.save(f"challenge_score_{index}",rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]==["inputs"]:
        run("challenge_inputs",{str(i):(set(),"v7_challenge",["make",str(i)],[f"results/challenge_inputs_{i}.csv"])for i in range(6)},6)
        emit.save("challenge_inputs",[q for i in range(6)for q in read(ROOT/"results"/f"challenge_inputs_{i}.csv")])
    elif sys.argv[1:]:
        {"make":create,"eval":evaluate}[sys.argv[1]](int(sys.argv[2]))
    else:
        verify_group(ROOT,"challenge_inputs",6)
        verify_group(ROOT,"choice",26)
        run("challenge_score",{str(i):(set(),"v7_challenge",["eval",str(i)],[f"results/challenge_score_{i}.csv"])for i in range(6)},6)
        emit.save("challenge_scores",[q for i in range(6)for q in read(ROOT/"results"/f"challenge_score_{i}.csv")])
