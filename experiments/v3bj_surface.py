"""Separate registration error and support geometry on the fixed room write inventory."""
from pathlib import Path
from hashlib import sha256
import os
from dataclasses import replace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from experiments.v3bf_activate import (source,allocate,cluster,faces,TRACKS,samples,read,digest,publish)
from experiments.v3bf_support import groups
from experiments.v3bf_scan import pairs,source_folder
from experiments.v3bj_address import S,ROOT,OUT,PARENTS
from splatgain.v3be_surface import replacement
from splatgain.v3.tum import poses

TRACKS_USED=("raw","orb2","orb_dense","sift8","sift8_tether","smooth","reference")
ARMS=("prior","clear","round","physical","detached","isolated","add","weak")
ORDER=tuple((architecture,clock) for architecture in PARENTS for clock in TRACKS_USED)
BASE=Path(os.environ["BASE"])


def cameras(name):
    raw=TRACKS["raw"]/"external"/S/"mav0"
    old,files=samples(raw)
    ids=[int(n[:6]) for n in files]
    assert ids==list(range(0,1352,8)) and len(ids)==169
    if name=="reference":
        # Privileged diagnostic only. No query image is used to build a field.
        folder=source_folder(S,4)
        packet,_=pairs(folder)
        refs=poses(folder,[z[0] for z in packet])
        truth=np.stack([refs[packet[i][0]] for i in ids])
        target=old[0]@np.linalg.solve(truth[0],truth)
    else:
        d={"raw":TRACKS["raw"],"smooth":TRACKS["fixed"]}.get(name,BASE/"faster"/name)
        path=d/"external"/S/"mav0"
        target,others=samples(path)
        assert files==others
        assert read(path/"depth0/data.csv")==read(raw/"depth0/data.csv")
        target=old[0]@np.linalg.solve(target[0],target)
    assert np.isfinite(target).all()
    if name=="raw":
        assert np.allclose(old,target)
        return ids,old,np.tile(np.eye(4),(len(old),1,1))
    return ids,target,target@np.linalg.inv(old)


def transform(g,identity,change):
    if np.array_equal(change,np.broadcast_to(np.eye(4),change.shape)):
        return g.copy()
    a=change[identity]
    result=g.copy()
    result[:,:3]=np.einsum("nij,nj->ni",a[:,:3,:3],g[:,:3])+a[:,:3,3]
    original=Rotation.from_quat(g[:,[4,5,6,3]])
    result[:,3:7]=(Rotation.from_matrix(change[:,:3,:3])[identity]*original).as_quat()[:,[3,0,1,2]]
    assert np.array_equal(result[:,7:],g[:,7:])
    return result


def carry(model,changes):
    """Least-squares rigid transfer of a strip. Center and rotation each get one vote per observing frame."""
    q=model.sheet
    R=Rotation.from_matrix(changes[:,:3,:3]).mean().as_matrix()
    positions=changes[:,:3,:3]@q.center+changes[:,:3,3]
    average=positions.mean(0)
    delta=np.linalg.norm(positions-average,axis=1)
    transferred=replace(q,center=average,basis=R@q.basis)
    return replace(model,sheet=transferred),float(np.sqrt(np.mean(delta**2)))


def instantiate(base,updated,pieces,arm):
    source0=base.copy() if arm=="isolated" else updated.copy()
    parts=[]
    for before,moved,old in pieces:
        if arm not in ("prior","add"):
            source0[old,10]=0.
        model=before if arm=="detached" else moved
        style=arm if arm in ("round","weak") else "physical"
        cloud=replacement(model,style)
        if arm in ("prior","clear"):
            cloud[:,10]=0.
        parts.append(cloud)
    return np.vstack([source0,*parts])


def build(architecture):
    address=ROOT/(architecture+"_address.npy")
    receipt,=[r for r in read(OUT/"identity.csv") if r["system"]==architecture]
    assert digest(address)==receipt["address"]
    owner=np.load(address,allow_pickle=False)//384
    g,record,items,_=source("raw",S,architecture)
    assert len(g)==len(owner)==int(receipt["points"]) and record["map_id"]==receipt["source"]
    proposals=allocate(g,cluster(items))
    get=groups(architecture)
    assert len(proposals)==len(get)>0
    d=ROOT/architecture
    d.mkdir(exist_ok=True,parents=True)
    stored={}
    measurements,table=[],[]
    for clock in TRACKS_USED:
        ids,poses,change=cameras(clock)
        lookup={i:j for j,i in enumerate(ids)}
        updated=transform(g,owner,change)
        track=sha256(poses.astype("<f8").tobytes()).hexdigest()
        plans=[]
        boxes=[]
        for j,((model,current,extra),(q,frames)) in enumerate(zip(proposals,get,strict=True)):
            assert np.array_equal(q.center,model.sheet.center)
            selected=np.array([lookup[i] for i in sorted(frames)])
            moved,residual=carry(model,change[selected])
            if clock=="raw":
                moved=model
            plans.append((model,moved,current))
            boxes.append([faces(model),faces(moved)])
            measurements.append(dict(system=architecture,clock=clock,group=j,source_count=len(frames),
                    near=len(current),replacements=len(model.indices),shift_mm=1000.*np.linalg.norm(moved.sheet.center-q.center),
                    scatter_mm=1000.*residual,orientation_deg=np.degrees(Rotation.from_matrix(
                         moved.sheet.basis@q.basis.T).magnitude())))
        path=d/(clock+"_bounds.npy")
        np.save(path,np.asarray(boxes),allow_pickle=False)
        for arm in ARMS:
            cloud=instantiate(g,updated,plans,arm)
            h=sha256(cloud.tobytes()).hexdigest()
            if h not in stored:
                stored[h]=(clock,arm)
                dest=d/f"{clock}_{arm}.npy"
                np.save(dest,cloud,allow_pickle=False)
            chosen,kind=stored[h]
            p=d/f"{chosen}_{kind}.npy"
            assert np.array_equal(np.load(p,allow_pickle=False),cloud)
            table.append(dict(system=architecture,clock=clock,arm=arm,source_clock=chosen,source_arm=kind,
                    reference=int(clock=="reference"),writes=len(ids),points=len(cloud),
                    active=int((cloud[:,10]>0).sum()),bytes=p.stat().st_size,track=track,
                    source=record["map_id"],field=h,file=digest(p),box=digest(path)))
    publish(d,"edits",measurements)
    publish(d,"maps",table)
    print(architecture,len(table),len(stored),flush=True)


def seal():
    rows=[]
    edits=[]
    for p in PARENTS:
        d=ROOT/p
        group=read(d/"maps.csv")
        assert len(group)==len(ARMS)*len(TRACKS_USED)
        assert len({q["points"] for q in group})==len({q["bytes"] for q in group})==1
        for r in group:
            assert r["file"]==digest(d/(r["source_clock"]+"_"+r["source_arm"]+".npy"))
            assert r["box"]==digest(d/(r["clock"]+"_bounds.npy"))
        rows+=group
        edits+=read(d/"edits.csv")
    publish(OUT,"edits",edits)
    publish(OUT,"maps",rows)
    print("closed",len(rows),len(edits),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    assert __debug__
    for p in PARENTS:
        build(p)
    seal()
