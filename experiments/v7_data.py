"""Known interventions on real write-only data; no test views or masks are loaded here."""
import json
import os
import sys
from functools import lru_cache

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from experiments.v7_map import ROOT,DEV,PRIVATE,MODES,BANK,atomic,run,sha,read,setup,source,emit
from experiments.v5_data import CASES
from splatgain.v7_observe import packet,render

DATA=ROOT/"observations"
ALTER=("mix1","mix2","mix3")
EVAL=("mix4","camera","surface","missing")
PUBLIC=tuple(s for s in DEV if s not in PRIVATE)


def distort(T,g,rng,mode):
    """Camera perturbations and disjoint 3D cells for old-surface movement and removal."""
    m=len(T)
    active=rng.random(m)<(.55 if mode!="camera"else .8)
    if mode in ("surface","missing"):
        active[:]=False
    active[0]=False
    rot=rng.normal(size=(m,3))
    rot*=rng.uniform(.004,.028,(m,1))/np.linalg.norm(rot,axis=1,keepdims=True)
    shift=rng.normal(size=(m,3))
    shift*=rng.uniform(.008,.060,(m,1))/np.linalg.norm(shift,axis=1,keepdims=True)
    rot*=active[:,None]
    shift*=active[:,None]
    U=T.copy()
    U[:,:3,:3]=Rotation.from_rotvec(rot).as_matrix()@U[:,:3,:3]
    U[:,:3,3]+=shift
    # A world-fixed grid, independent from the camera flags.
    xyz=g[:,:3]
    pitch=rng.uniform(.18,.50)
    cell=np.floor((xyz+pitch*rng.random(3))/pitch)
    _,ix=np.unique(cell,axis=0,return_inverse=True)
    ix=ix.ravel()
    n=ix.max()+1
    value=rng.random(n)
    motion=value<.30
    erase=(value>=.30)&(value<.55)
    dv=rng.normal(size=(n,3))
    dv*=rng.uniform(.045,.18,(n,1))/np.linalg.norm(dv,axis=1,keepdims=True)
    if mode in ("missing","camera"):
        motion[:]=False
    if mode in ("surface","camera"):
        erase[:]=False
    move=(dv*motion[:,None])[ix]
    retain=~erase[ix]
    assert retain.any()
    displaced=g.copy()
    displaced[:,:3]+=move
    return U,(-np.c_[shift/.02,rot/.01]).astype("f"),(g,displaced,g[retain],displaced[retain])


def attribution(losses):
    """Exact three-player Shapley differences for all eight rendered subsets."""
    parts=[]
    for bit in (1,2,4):
        values=[]
        for state in range(8):
            if state&bit:
                continue
            weight=1/6 if state.bit_count()==1 else 1/3
            values.append(weight*(losses[state|bit]-losses[state]))
        parts.append(sum(values))
    return torch.stack(parts,-1)


def at_loss(g,T,k,z,ids):
    f=torch.as_tensor(g,dtype=torch.float,device="cuda")
    V=torch.linalg.inv(f.new_tensor(T))
    fx,fy,cx,cy=k
    K=f.new_tensor([[fx,0,cx+.5],[0,fy,cy+.5],[0,0,1]])
    h,w=z.shape[1:]
    terms=[]
    for i in range(0,len(z),4):
        sl=slice(i,i+4)
        img,op,_=render(f,V[sl],K,h,w)
        ed=img[...,3].flatten(1).gather(1,ids[sl])
        alpha=op[...,0].flatten(1).gather(1,ids[sl])
        y=z[sl].flatten(1).gather(1,ids[sl])
        terms.append(loss(ed,alpha,y))
    return torch.cat(terms)


def loss(ed,op,d):
    # Metres of capped axial error with a continuous uncovered-surface cost.
    return (ed-d).abs().clamp(max=.25)+.15*(1.-op)


def labels(b,worlds,T,U,k,z,twist):
    measured=torch.as_tensor(z.astype("f")/5000.,device="cuda")
    losses=[]
    for i in range(7):
        losses.append(at_loss(worlds[i//2],U if i%2 else T,k,measured,b["px"]))
    losses.append(loss(b["ed"],b["opacity"],b["depth"]))
    effect=attribution(losses)
    assert torch.allclose(effect.sum(-1),losses[7]-losses[0],atol=5.e-6,rtol=1.e-5)
    weight=effect.clamp_min(0.)
    largest,which=weight.max(-1)
    detected=(largest>.012)&(largest>.6*weight.sum(-1))&((losses[7]-losses[0])>.010)
    clean=(effect.abs().amax(-1)<.005)&(losses[-1]<.032)
    supervised=(losses[0]<.055)&b["legal"]&(detected|clean)
    label=torch.where(supervised,(which+1)*detected,-1)
    return dict(y=label,credit=effect,base_loss=losses[0],end_loss=losses[-1],goal=effect.new_tensor(twist))


def location(s,m,mode):
    return DATA/m/mode/s


def plan():
    return [(s,"direct",variant)for s in CASES for variant in ("real",*ALTER)]+[
        (s,m,"real")for s in DEV for m in MODES]+[(s,"direct",v)for s in PUBLIC for v in EVAL]


@torch.inference_mode()
def prepare(s,m,mode):
    c,z,k,T,g=source(s,m)
    dest=location(s,m,mode)
    dest.mkdir(exist_ok=True,parents=True)
    seed=1523+list(CASES+DEV).index(s)*17+["real",*ALTER,*EVAL].index(mode)
    if mode=="real":
        b=packet(c,z,k,T,g)
        sup={}
    else:
        if s in PUBLIC:
            # Twelve evenly spaced raw writing frames; only for controlled diagnostics.
            ids=np.unique(np.rint(np.linspace(0,len(T)-1,min(len(T),12))).astype(int))
            c,z,T=c[ids],z[ids],T[ids]
        U,twist,worlds=distort(T,g,np.random.default_rng(seed),mode)
        b=packet(c,z,k,U,worlds[-1])
        sup=labels(b,worlds,T,U,k,z,twist)
    assert all(torch.isfinite(t).all() for t in (*b.values(),*sup.values()))
    file=dest/"bank.pt"
    cpu=lambda a:{k:v.contiguous().cpu() for k,v in a.items()}
    torch.save({"inputs":cpu(b),"labels":cpu(sup)},file.with_suffix(".part"))
    file.with_suffix(".part").replace(file)
    counts=[int((sup["y"]==i).sum())for i in range(4)]if sup else [0]*4
    rec=dict(scene=s,start=m,variant=mode,seed=seed,frames=len(T),legal=int(b["legal"].sum()),
             **dict(zip(("unchanged","camera","surface","missing"),counts)),
             source=sha(BANK/s/"seal.json"),file=sha(file))
    atomic(dest/"seal.json",rec)
    print(s,m,mode,counts)


def load(s,m="direct",mode="real",training=False):
    if training:
        assert s in CASES and mode in ("real",*ALTER)
    dest=location(s,m,mode)
    record=json.loads((dest/"seal.json").read_text())
    file=dest/"bank.pt"
    assert record["source"]==sha(BANK/s/"seal.json")and sha(file)==record["file"]
    data=torch.load(file,weights_only=True,map_location="cuda")
    b=data["inputs"]
    if training:
        b["target"]=target(s)
    return b,data["labels"]


@lru_cache(maxsize=72)
def target(s):
    assert s in CASES
    p=BANK/s/"target.npz"
    assert sha(p)==json.loads((p.parent/"seal.json").read_text())["files"][p.name]
    with np.load(p)as a:
        return tuple(torch.as_tensor(a[k].astype(typ),device="cuda")for k,typ in
                      (("rgb","u1"),("z","i4"),("T","f")))


def queue():
    jobs={}
    for i in range(6):
        group=plan()[i::6]
        jobs[str(i)]=(set(),"v7_data",[str(i)],[str(location(*q).relative_to(ROOT)/"seal.json") for q in group])
    run("observe",jobs,6)
    rows=[]
    for s,m,v in plan():
        rec=json.loads((location(s,m,v)/"seal.json").read_text())
        assert rec["variant"]==v and rec["scene"]==s and rec["start"]==m
        if s not in PRIVATE:
            rows.append(rec)
    emit.save("observations",rows)


if __name__=="__main__":
    os.umask(0o077)
    if not sys.argv[1:]:
        queue()
    else:
        setup()
        torch.cuda.set_per_process_memory_fraction(.14)
        for q in plan()[int(sys.argv[1])::6]:
            prepare(*q)
