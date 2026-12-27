"""Diagnosis after registered source trajectories are frozen. Never used by the mapper."""
from pathlib import Path
from hashlib import sha256
import os
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3bj_surface import cameras,S,PARENTS,read,publish,digest
from experiments.v3bj_projection import check_patches,measurements,board
from experiments import v3bk_fit as landmark,v3bn_maps as direct

HOME=Path(os.environ["SG_RUN"])/"revisit_projection"
OUT=HOME.parent/"results/v3bo"
CASES=("raw",*tuple("bk_"+n for n in landmark.MODES if n!="raw"),
       *tuple("bn_"+n for n in direct.MODES if n!="raw"))
assert len(set(CASES))==15


def location(name):
    return (landmark.where(S,"raw") if name=="raw" else
           (landmark.where(S,name[3:]) if name.startswith("bk_") else direct.where(S,name[3:])))


def available():
    ids,original,_=cameras("raw")
    group={}
    for k in CASES:
        folder=location(k)
        receipts=landmark.OUT if k=="raw" or k.startswith("bk_") else direct.OUT
        mode=k if k=="raw" else k[3:]
        reg,=[r for r in read(receipts/"tracks.csv") if r["scene"]==S and r["mode"]==mode]
        assert reg["track"]==digest(folder/"full.npz")
        with np.load(folder/"full.npz",allow_pickle=False) as data:
            active=data["ids"]%8==0
            assert data["ids"][active].tolist()==ids
            P=data["T"][active]
        assert np.allclose(P[0],original[0],atol=1.e-7)
        if k=="raw":
            assert np.allclose(P,original,atol=1.e-7)
            P=original
        delta=P@np.linalg.inv(original)
        if k=="raw":
            delta=np.tile(np.eye(4),(len(P),1,1))
        group[k]=(ids,P,delta)
    return group


def aligned(T,goal):
    # Closed SO(3) Procrustes on six fixed 0.7 m basis probes per camera.
    signs=np.concatenate([np.eye(3),-np.eye(3)])*.7
    def array(q):
        return (signs[None]@q[:,:3,:3].transpose(0,2,1)+q[:,None,:3,3]).reshape(-1,3)
    a,b=array(T),array(goal)
    q,r=a.mean(0),b.mean(0)
    A=(a-q).T@(b-r)
    U,s,V=np.linalg.svd(A)
    V[-1]*=np.sign(np.linalg.det(V.T@U.T))
    R=V.T@U.T
    d=np.eye(4)
    d[:3,:3]=R
    d[:3,3]=r-R@q
    assert np.isclose(np.linalg.det(R),1.)
    return d


def geometry(T,ref):
    u=np.linalg.solve(ref,T)
    D=np.linalg.norm(u[:,:3,3],axis=1)*1000.
    a=np.degrees(Rotation.from_matrix(u[:,:3,:3]).magnitude())
    return dict(mm=float(np.sqrt((D**2).mean())),degrees=float(np.sqrt((a**2).mean())))


def run():
    # This phase re-examines the same 33 queries, with no new map construction.
    registered=available()
    ids,original,_=registered["raw"]
    registered["reference"]=cameras("reference")
    goal=registered["reference"][1]
    candidates={}
    track=[]
    for clock,(indices,P,D) in registered.items():
        assert indices==ids
        d=aligned(P,goal)
        for group,adjusted in (("first",np.eye(4)),("rigid",d)):
            Q=adjusted@P
            key=clock if group=="first" else clock+"_aligned"
            candidates[key]=(ids,Q,adjusted@D)
            track.append(dict(mode=key,clock=clock,alignment=group,writes=len(ids),**geometry(Q,goal),
                   rotate_deg=np.degrees(Rotation.from_matrix(adjusted[:3,:3]).magnitude()),
                   translation_mm=1000.*np.linalg.norm(adjusted[:3,3]),track=sha256(P.tobytes()).hexdigest()))
    sensors=list(measurements("held"))
    assert len(sensors)==33
    data,images=check_patches(candidates,None,sensors)
    for r in data:
        j,k=int(r["group"]),r["clock"]
        old=images[j,"reference"]["xy"]
        offset=images[j,k]["xy"]-old
        r.update(example=359 if j==0 else 39,dx_compact_relative_ref=offset[0],dy_compact_relative_ref=offset[1])
    assert len(data)==96 and len(track)==32
    OUT.mkdir(exist_ok=True,parents=True)
    publish(OUT,"samples",data)
    publish(OUT,"registration",track)
    board(images,[("Fitting frame 368","Original admission","fit"),("Held frame 359","Multiview, nominal","bk_pinhole"),
          ("Held frame 359","Multiview, lower weight","bk_bearing"),("Held frame 359","Original ORB, new fit","bn_ray4")],
          OUT/"transfer.png")
    print(len(data),len(track),digest(OUT/"transfer.png"),flush=True)


if __name__=="__main__":
    assert __debug__
    cv2.setNumThreads(1)
    run()
