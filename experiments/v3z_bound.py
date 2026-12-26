"""Continuous reconstruction under a raw-sensor pose constraint. Separate pose audit after sealing."""
from pathlib import Path
from collections import Counter
from statistics import mean
from dataclasses import replace
import sys
import time
import os
import numpy as np
import cv2
import torch
from scipy.spatial.transform import Rotation

from experiments.v3z_protocol import PUB,OUT,DEV,DOMAIN,load,sensor,propose,read,publish,digest
from experiments.v3x_compare import metric,readout,encode,refine,SUMMARY
from experiments.v3z_train import restore,signature,SEEDS,KINDS
from splatgain.v3z_guard import system,equations,minimize,trust_step,cost,evidence,Profile,solve
from splatgain.v3z_actions import move,emit,alter,tile,STEP
from splatgain.v3.tum import pairs,poses,verify_track

ROOT = OUT/"bounded"
STATIC = ("zero","sensor","radial","penalty","sequential","joint","recast","plain","quarter")
EXPERIMENT = (*KINDS,"blind","shift","no_preview")
LEARNED = tuple(f"{a}_{k}" for k in SEEDS for a in EXPERIMENT)


def version():
    root = Path(__file__).resolve()
    lib = root.parents[1]/"src/splatgain/v3z_guard.py"
    from hashlib import sha256
    return sha256((signature()+digest(root)+digest(lib)).encode()).hexdigest()


def shifted(G,x):
    """r <- r + J x0 in the local small-increment approximation."""
    M = torch.eye(9,dtype=G.dtype,device=G.device)
    M[:6,8] = x
    return M.T@G@M


def write(s,P,pose,X,a):
    T = move(pose,X,limit=False)
    field = alter(s.field,P[2],a[:,0])
    weights = a[tile(s.index),1]
    extra = emit(s,T,weights)
    return torch.cat([field,extra[weights>0.]],0),T


def policy(raw,P,S,t,arm,net):
    p = equations(P[0])
    state = raw
    if arm in ("plain","quarter"):
        x,a = solve(p)
        if arm=="quarter":
            x = .25*x
    elif arm=="recast" or net is not None:
        x0,_ = Profile(p["H"],S,t).camera(p["f"])
        step = trust_step(x0)[0].float()
        state = replace(raw,pose=move(raw.pose,step,limit=False))
        P = propose(state)
        initial = step/step.new_tensor(STEP)
        corrected = shifted(P[0],initial)
        coeff = None
        if net is not None:
            name = arm.rsplit("_",1)[0]
            intervention = "none" if name in KINDS else name
            _,_,coeff = net(state,P,intervene=intervention)
        p = equations(corrected,coeff)
        x,a = minimize(p,S,t)
    else:
        x,a = minimize(p,S,t,strategy=arm)
    # One positive factor for both rotation and translation keeps zero in the feasible segment.
    actual = trust_step(x)[0].float()
    sent = (actual.double()/x.new_tensor(STEP))[None]
    difference = cost(S,t,sent)
    scale = 1.+(sent*t).abs().sum()
    if arm not in ("penalty","plain","quarter"):
        assert (difference<=2.e-6*scale).all()
    g,T = write(state,P,raw.pose,actual,a[0].float())
    return g,T,float(difference),float(scale)


@torch.no_grad()
def map_stream(data,arm,net):
    g = data.T.new_empty((0,14))
    init = sensor(data,0,g,data.T[0])
    g = emit(init,init.pose,data.T.new_ones(len(init.index)))
    trace,positions = [],[init.pose]
    for i in range(1,len(data.T)):
        size = len(g)
        s = sensor(data,i,g,data.T[i])
        P = propose(s)
        S,t = evidence(data,i)
        g,T,delta,mass = policy(s,P,S,t,arm,net)
        assert 0<=len(g)-size<=1200 and g.isfinite().all() and T.isfinite().all()
        positions.append(T)
        trace.append(dict(write=i,added=len(g)-size,points=len(g),delta=delta,normalized=delta/mass,
                          move_mm=1000.*float((T[:3,3]-data.T[i,:3,3]).norm())))
    return g,trace,torch.stack(positions).cpu().numpy()


def compare_poses(scene,positions):
    # Motion capture is read solely for this post-seal audit.
    root = DOMAIN["smooth"]
    seq,_ = pairs(root/"data"/("rgbd_dataset_freiburg"+scene))
    stamp = [q[0] for q in seq]
    truth = poses(root/"data"/("rgbd_dataset_freiburg"+scene),stamp)
    original = verify_track(seq,read(root/"tracks"/(scene+".csv")))
    keys = sorted(i for i in original if i%8==0)
    common = [i for i in keys if stamp[i] in truth]
    assert len(keys)==len(positions)
    gauge = original[common[0]]@np.linalg.inv(truth[stamp[common[0]]])
    x = np.stack([positions[j] for j,i in enumerate(keys) if stamp[i] in truth])
    y = np.stack([gauge@truth[stamp[i]] for i in common])
    delta = np.linalg.inv(y)@x
    trans = np.linalg.norm(delta[:,:3,3],axis=1)
    angular = np.rad2deg(Rotation.from_matrix(delta[:,:3,:3]).magnitude())
    return dict(matched=len(common),rmse_cm=100.*np.sqrt(np.mean(trans**2)),p90_cm=100.*np.percentile(trans,90),
                angle_deg=np.mean(angular))


def run(scene,phase):
    assert scene in DEV
    os.chdir(DOMAIN["smooth"])
    data,info = load("smooth",scene)
    arms = STATIC if phase=="analytic" else LEARNED
    for arm in arms:
        d = ROOT/scene/arm
        d.mkdir(parents=True,exist_ok=True)
        if (d/"receipt.csv").exists():
            r, = read(d/"receipt.csv")
            assert r["track"]==info["track"] and r["sha"]==digest(d/"field.sg16") and r["code"]==version()
            continue
        net = None
        weights = "fixed"
        if phase=="learned":
            name,k = arm.rsplit("_",1)
            net,h = restore(name if name in KINDS else "attention",int(k))
            weights = h["weights"]
        torch.cuda.synchronize()
        before = time.monotonic()
        g,trace,tracks = map_stream(data,arm,net)
        torch.cuda.synchronize()
        elapsed = time.monotonic()-before
        result,loss = refine(g,data,steps=3,mode="uniform",robust_scale=None)
        sha,size = encode(result,d)
        publish(d,"trace",trace)
        np.save(d/"applied.npy",tracks,allow_pickle=False)
        record = dict(**info,arm=arm,weights=weights,sha=sha,bytes=size,points=len(g),code=version(),
                   applied=digest(d/"applied.npy"),trace=digest(d/"trace.csv"),overlap_s=elapsed,
                   movement_mm=mean(v["move_mm"] for v in trace),worst=max(v["normalized"] for v in trace),
                   increase=sum(v["normalized"]>2.e-6 for v in trace),
                   before=loss[0]["objective"],after=loss[-1]["objective"])
        publish(d,"receipt",[record])
        print("sealed",scene,arm,len(g),record["movement_mm"],record["increase"],flush=True)
        del g,result,net
    del data
    cnn = metric()
    for arm in arms:
        d = ROOT/scene/arm
        h, = read(d/"receipt.csv")
        assert h["applied"]==digest(d/"applied.npy")
        if (d/"report.csv").is_file():
            continue
        track = compare_poses(scene,np.load(d/"applied.npy",allow_pickle=False))
        values = readout(scene,d,cnn)
        publish(d,"report",[dict(**track,**values,views_sha=digest(d/"views.csv"))])
        print(scene,arm,values["ok10_pct"],track["rmse_cm"],flush=True)


def collect(phase):
    arms = STATIC if phase=="analytic" else STATIC+LEARNED
    receipts,table,macro = [],[],[]
    for scene in DEV:
        ref, = read(DOMAIN["smooth"]/f"scores/{scene}/anchor_0/summary.csv")
        for a in arms:
            d = ROOT/scene/a
            r, = read(d/"receipt.csv")
            q, = read(d/"report.csv")
            assert r["sha"]==digest(d/"field.sg16") and r["trace"]==digest(d/"trace.csv")
            assert r["code"]==version() and r["applied"]==digest(d/"applied.npy")
            assert q["views_sha"]==digest(d/"views.csv")
            assert all(q[k]==ref[k] for k in ("views","planned","valid","missing"))
            assert r["track"]==ref["track"] and r["writes"]==ref["writes"]
            receipts.append(r)
            name,seed = (a,0) if a in STATIC else a.rsplit("_",1)
            table.append(dict(scene=scene,arm=name,seed=seed,**{k:r[k] for k in
                         ("movement_mm","increase","points","bytes")},**q))
    for a in sorted({q["arm"] for q in table}):
        part = [q for q in table if q["arm"]==a]
        assert len(part)==(4 if a in STATIC else 12)
        macro.append(dict(arm=a,fields=len(part),violations=sum(int(q["increase"]) for q in part),
                    **{k:mean(float(q[k]) for q in part) for k in
                    ("rmse_cm","p90_cm","angle_deg","movement_mm","bytes",*SUMMARY)}))
    name = "guard_analytic" if phase=="analytic" else "guard"
    for k,rows in (("",table),("_receipts",receipts),("_summary",macro)):
        publish(PUB,name+k,rows)
    print("guard complete",len(table),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    assert sys.argv[2] in ("analytic","learned")
    if sys.argv[1]=="collect":
        collect(sys.argv[2])
    else:
        run(sys.argv[1],sys.argv[2])
