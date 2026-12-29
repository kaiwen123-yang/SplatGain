"""Change only the writing poses, then rebuild every atom and all protected updates from RGB-D."""
import os
import json
import sys
import csv
import subprocess
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from experiments.v7_map import ROOT,source,read,run,atomic,sha,setup,emit,reference
from experiments.v5_summary import verify_group
from experiments import v5_data
from experiments.v7_visits import split
from experiments.v7_flow import load as links
from experiments.v7_prior_pose import FOLDS
from experiments.v7_alignment import local
from splatgain.v3x_compact import unpack
from splatgain.v7_alignment_probe import apply,nearest,estimate,support
from splatgain.v7_service import map_inputs,load_weights
from splatgain.v5_wire import decode,encode

HOME=ROOT/"write_pose"
ARMS=("repeat","bilateral","recent","conservative","reverse","misplaced")
SETTINGS=("identity","full","witness")


def align(T,k,d,part):
    poses=d.new_tensor(T)
    group=torch.as_tensor(part,device=d.device)
    K=d.new_tensor([[k[0],0.,k[2]],[0.,k[1],k[3]],[0.,0.,1.]])
    h,w=d.shape[1:]
    pixels=torch.arange(h*w,device=d.device).reshape(h,w)
    train=pixels[3::8,3::8].flatten()
    test=pixels[7::8,7::8].flatten()
    assert not torch.isin(train,test).any()
    steps=[];approved=[]
    for i in range(0,len(T),16):
        seq=slice(i,i+16)
        q=poses[seq]
        views=d[seq]
        cameras=K[None].expand(len(q),-1,-1)
        ids=torch.arange(i,i+len(q),device=d.device)
        opposite=group[seq,None]!=group[None]
        cost=torch.cdist(q[:,:3,3],poses[:,:3,3])+1.4*(1.-q[:,:3,2]@poses[:,:3,2].T)
        other=cost.masked_fill(~opposite,torch.inf).argsort(dim=1,stable=True)[:,:4]
        same=cost.masked_fill(opposite|(ids[:,None]==torch.arange(len(poses),device=d.device)[None]),torch.inf)
        same=same.argsort(dim=1,stable=True)[:,:4]
        assert (group[other]!=group[seq,None]).all()and (group[same]==group[seq,None]).all()and (same!=ids[:,None]).all()
        p=local(views,cameras,train)
        mask=(p[...,2]>=.30)&(p[...,2]<=8.)
        step=estimate(q,p,mask,poses,k,d,other)
        points=local(views,cameras,test)
        valid=(points[...,2]>=.30)&(points[...,2]<=8.)
        changed=apply(q,.5*step)
        checks=[]
        for selection in (other,same):
            before=support(q,points,valid,poses,k,d,selection)
            after=support(changed,points,valid,poses,k,d,selection)
            diff=after-before
            checks.append(diff[:,2]+.5*diff[:,1]+.2*diff[:,0])
        accepted=(checks[0]>0.)&(checks[1]>=0.)
        steps.append(step)
        approved.append(accepted)
    update=torch.cat(steps)
    # The earliest map camera defines the gauge. The previous service is never imported by this estimator.
    update[0]=0.
    accepted=torch.cat(approved)
    output=dict(repeat=T)
    variations=dict(bilateral=.5*update,recent=update*group[:,None],conservative=.5*update*accepted[:,None],
                    reverse=-.5*update,misplaced=.5*update.roll(17,0))
    for tag,x in variations.items():
        x[0]=0.
        U=apply(poses.double(),x.double()).cpu().numpy()
        U[(x==0).all(1).cpu().numpy()]=T[(x==0).all(1).cpu().numpy()]
        assert np.array_equal(U[0],T[0])and np.isfinite(U).all()
        output[tag]=U
    return output


def seed(s,k,T,tag):
    src=v5_data.source(s)
    folder=HOME/s/tag
    dest=folder/"mav0"
    dest.mkdir(exist_ok=True,parents=True)
    for key in ("rgb0","depth0"):
        channel=dest/key
        if not channel.exists():
            channel.symlink_to(src/key,target_is_directory=True)
        assert channel.samefile(src/key)
    p=dest/"gt_trajectory.csv"
    original=src/"gt_trajectory.csv"
    if tag=="repeat":
        p.write_bytes(original.read_bytes())
    else:
        table=read(original)
        with p.open("w",newline="")as f:
            rows=csv.writer(f,lineterminator="\n")
            rows.writerow("timestamp px py pz qx qy qz qw".split())
            for row,pose in zip(table,T,strict=True):
                rows.writerow([row["timestamp"],*pose[:3,3],*Rotation.from_matrix(pose[:3,:3]).as_quat()])
    path=folder/"seed.sg16"
    intrinsics=v5_data.calibration(s)
    expected=np.array([k[0]/4,k[1]/4,(k[2]-1)/4,(k[3]-1)/4])
    actual=intrinsics.ravel()[[0,4,2,5]]
    assert np.allclose(expected,actual,rtol=1.e-6)
    argv=[v5_data.SEED,"--input",dest,"--out",path,"--stride","4","--steps","3",
          "--visibility","6,1,12,1,1.25,2,3","--consensus","3,2,0.40","--intrinsics",
          ",".join(str(float(x))for x in actual)]
    old=json.loads((v5_data.BANK/s/"mapper.json").read_text())
    executable=sha(v5_data.SEED)
    assert old["binary"]==executable
    if not (folder/"response.json").exists():
        obj=json.loads(subprocess.check_output(argv))
        atomic(folder/"response.json",obj)
    item=json.loads((folder/"response.json").read_text())
    # v5 recorded the binary in the wrapper. The executable returns map and camera IDs only.
    assert sha(v5_data.SEED)==executable
    assert item["steps"]==old["steps"] and item["stride"]==old["stride"]
    assert item["sensor"]==old["sensor"]and item["camera_csv"]==sha(p)
    assert item["map_id"]==sha(path)and item["writes"]==old["writes"]==len(T)
    return unpack(path.read_bytes()),item


@torch.inference_mode()
def build(fold):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    s="lap"+str(fold)
    c,z,k,T,g=source(s,"direct")
    poses=align(T,k,torch.tensor(z.astype("f")/5000.,device="cuda"),split(s,len(T)))
    params,=read(ROOT/"results/inference.csv")
    net=load_weights(ROOT/"inference"/params["file"],params["sha256"])
    e=links(s,"full")
    records=[]
    for tag in ARMS:
        folder=HOME/s/tag
        X=poses[tag]
        h,details=seed(s,k,X,tag)
        value=map_inputs(net,c,z,k,X,h,e,"protected")
        field=folder/"field.sgx"
        field.write_bytes(value)
        seed_map=folder/"initial.sgx"
        seed_map.write_bytes(encode(h))
        shift=np.linalg.norm(X[:,:3,3]-T[:,:3,3],axis=1)
        change=Rotation.from_matrix(X[:,:3,:3]@T[:,:3,:3].transpose(0,2,1)).magnitude()
        row=dict(fold=fold,arm=tag,writes=len(T),active=int(((shift+change)>1.e-5).sum()),
                 initial=len(h),points=len(decode(value)),avg_mm=float(shift.mean()*1000),
                 avg_mrad=float(change.mean()*1000),same_initial=int(np.array_equal(g,h)))
        records.append(dict(result=row,source=details["sensor"],camera=details["camera_csv"],
                        initial=sha(seed_map),field=sha(field),model=params["sha256"]))
        print(row)
    atomic(HOME/s/"seal.json",records)


def check(fold):
    s="lap"+str(fold)
    rows=json.loads((HOME/s/"seal.json").read_text())
    origin=json.loads((v5_data.BANK/s/"mapper.json").read_text())
    assert tuple(t["result"]["arm"]for t in rows)==ARMS
    for row in rows:
        p=HOME/s/row["result"]["arm"]
        assert row["field"]==sha(p/"field.sgx")and row["initial"]==sha(p/"initial.sgx")
        assert row["source"]==origin["sensor"]and row["camera"]==sha(p/"mav0/gt_trajectory.csv")
    assert rows[0]["camera"]==origin["camera_csv"]
    return [t["result"]for t in rows]


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        build(int(sys.argv[1]))
    else:
        verify_group(ROOT,"prior_sensor",3)
        tasks={str(i):(set(),"v7_rebuild_pose",[str(i)],[f"write_pose/lap{i}/seal.json"])for i in FOLDS}
        run("write_pose",tasks,1)
        emit.save("write_pose",[row for i in FOLDS for row in check(i)])
