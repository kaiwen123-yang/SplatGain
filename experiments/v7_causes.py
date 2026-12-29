"""Locked counterfactual test: unseen interventions on development sequences outside the training bank."""
import json
import os
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from experiments.v7_data import load,PUBLIC,EVAL,distort,location,at_loss,loss
from experiments.v7_map import ROOT,run,read,source,setup,emit
from experiments.v7_train import KINDS,SEEDS,restore
from experiments.v5_summary import verify_group

CONTROLS=("fixed","retain","nobirth","mute","neutral","permute")
ARMS=tuple(f"{k}_{j}"for j in SEEDS for k in KINDS)+CONTROLS


def models():
    for j in SEEDS:
        for k in KINDS:
            model,h=restore(k,j)
            yield f"{k}_{j}",model,"live"
            if (k,j)==("joint",11):
                for flag in CONTROLS:
                    yield flag,model,flag
            del model


def camera(U,x):
    # Exactly the bounded twist used in update().
    delta=2.5*torch.tanh(x/2.5).cpu().numpy()
    q=np.column_stack([.005*delta[:,3:],np.ones(len(delta))])
    V=U.copy()
    V[:,:3,:3]=Rotation.from_quat(q).as_matrix()@U[:,:3,:3]
    V[:,:3,3]+=.02*delta[:,:3]
    return V


def distances(T,S):
    vec=Rotation.from_matrix(T[1:,:3,:3]@S[1:,:3,:3].transpose(0,2,1)).as_rotvec()
    return dict(mm=1000*np.linalg.norm(T[1:,:3,3]-S[1:,:3,3],axis=-1).mean(),
                deg=180/np.pi*np.linalg.norm(vec,axis=-1).mean())


def confusion(out,sup):
    y=sup["y"].flatten()
    sel=y>=0
    logits=out["raw"][...,:4].flatten(0,1)[sel]
    p=logits.softmax(-1)
    y=y[sel]
    predicted=p.argmax(-1)
    weights=torch.bincount(y*4+predicted,minlength=16)
    delta=sup["credit"].view(-1,3)[sel]
    true_delta=torch.cat([torch.zeros_like(delta[:,:1]),delta],1)
    earned=true_delta.gather(1,predicted[:,None]).sum()
    ceiling=true_delta.amax(1).sum()
    nll=torch.nn.functional.cross_entropy(logits,y,reduction="sum")
    brier=(p-torch.nn.functional.one_hot(y,4)).square().sum()
    stats={"n":len(y),"nll":float(nll),"brier":float(brier),"earned_m":float(earned),"potential_m":float(ceiling)}
    stats.update({f"n{i//4}{i%4}":n for i,n in enumerate(weights.tolist())})
    return stats


def outcome(out,b,sup,U,T,z,k):
    from splatgain.v5_wire import encode,decode
    V=camera(U,out["x"])
    field=out["field"]
    old=len(b["g"])
    field=torch.cat([field[:old],field[old:][field[old:,10]*255>.5]])
    packed=torch.tensor(decode(encode(field.cpu().numpy())),device="cuda")
    cost=at_loss(packed,V,k,z,b["px"])
    saved=sup["end_loss"]-cost
    n=int(b["legal"].sum())
    stats=dict(legal=n,before_m=float((sup["end_loss"]*b["legal"]).sum()),after_m=float((cost*b["legal"]).sum()))
    for label in range(4):
        subset=sup["y"]==label
        stats["saved"+str(label)]=float((saved*subset).sum())
    return {**stats,**{"after_"+k:v for k,v in distances(T,V).items()}}


@torch.inference_mode()
def assess(group):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    batches=[]
    for s in PUBLIC[group::6]:
        _,z,k,T,g=source(s,"direct")
        ids=np.unique(np.rint(np.linspace(0,len(T)-1,min(len(T),12))).astype(int))
        z=torch.tensor(z[ids].astype("f")/5000.,device="cuda")
        T=T[ids]
        for mode in EVAL:
            b,sup=load(s,"direct",mode)
            rec=json.loads((location(s,"direct",mode)/"seal.json").read_text())
            U,x,worlds=distort(T,g,np.random.default_rng(rec["seed"]),mode)
            assert np.array_equal(x,sup["goal"].cpu().numpy())
            assert np.array_equal(worlds[-1],b["g"].cpu().numpy())
            base=at_loss(b["g"],U,k,z,b["px"])
            assert float((base-sup["end_loss"]).abs().max())<1.e-4
            batches.append((s,mode,b,sup,U,T,z,k))
    rows=[]
    for a,model,flag in models():
        for s,mode,b,sup,U,T,z,k in batches:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=model(b,flag)
            before=distances(T,U)
            rows.append(dict(scene=s,variant=mode,arm=a,before_mm=before["mm"],before_deg=before["deg"],
                        **confusion(out,sup),**outcome(out,b,sup,U,T,z,k)))
        print(a,len(rows))
    emit.save(f"cause_{group}",rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        assess(int(sys.argv[1]))
    else:
        verify_group(ROOT,"fit7",20)
        run("intervene",{str(i):(set(),"v7_causes",[str(i)],[f"results/cause_{i}.csv"])for i in range(6)},6)
        rows=[r for j in range(6)for r in read(ROOT/"results"/f"cause_{j}.csv")]
        assert len(rows)==len(PUBLIC)*len(EVAL)*len(ARMS)
        emit.save("causes",rows)
