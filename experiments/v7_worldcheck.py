"""Aggregate-only submap and source-camera checks of the returned-trajectory comparison."""
import os
import sys
import json
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
from experiments.v7_map import ROOT,source,setup,run,sha,emit,read,PRIVATE
from experiments.v7_returned import check,HOME,DEST,LEVELS,entries
from experiments.v7_pose_table import scene
from experiments.v5_summary import verify_group
from experiments.v3h_render import numbers
from splatgain.v7_index import selected


def world(ply,poses):
    merged=numbers(ply)
    tree=cKDTree(merged[:,:3])
    maximum=angle=peak=scale=0.
    extents=[]
    count=bad=0
    for d in sorted(ply.parents[2].glob("submap_*")):
        transform=np.loadtxt(d/"T_WK.txt")
        part,=d.glob("*/point_cloud.ply")
        local=numbers(part)
        if not len(local):
            continue
        xyz=local[:,:3]@transform[:3,:3].T+transform[:3,3]
        _,ids=tree.query(xyz[:min(512,len(xyz))])
        start=int(np.median(ids-np.arange(len(ids))))
        assert start>=0 and start+len(local)<=len(merged)
        world_part=merged[start:start+len(local)]
        extents.append((start,len(local)))
        diff=np.linalg.norm(world_part[:,:3]-xyz,axis=-1)
        count+=len(diff)
        bad+=int((diff>1.e-5).sum())
        maximum=max(maximum,float(diff.max()))
        def quaternion(a):
            return Rotation.from_quat(a[:,[59,60,61,58]])
        orientation=Rotation.from_matrix(transform[:3,:3])*quaternion(local)
        angle=max(angle,float((orientation.inv()*quaternion(world_part)).magnitude().max()))
        scale=max(scale,float(abs(world_part[:,55:58]-local[:,55:58]).max()))
        peak=max(peak,float(abs(world_part[:,54]-local[:,54]).max()))
    total=0
    for k,n in sorted(extents):
        assert k==total
        total+=n
    assert total==count==len(merged)
    return dict(submaps=len(extents),world_points=total,world_max=maximum,over_10um=bad,
                quaternion_angle=angle,scale_delta=scale,logit_delta=peak)


@torch.inference_mode()
def compare(s,level):
    setup()
    torch.cuda.set_per_process_memory_fraction(.084)
    import gsplat
    info,paths=check(s,level)
    assert info["valid"]and paths
    t,p=entries(DEST/level/s/"mav0/gt_trajectory.csv")
    pose=np.tile(np.eye(4),(len(p),1,1))
    pose[:,:3,:3]=Rotation.from_quat(p[:,3:]).as_matrix()
    pose[:,:3,3]=p[:,:3]
    matrices=world(paths[1],pose)
    c,d,k,T,_=source(s,"direct")
    assert len(c)==len(t)
    if level=="low":
        c,d=c[:,1::4,1::4],d[:,1::4,1::4]
        k=[k[0]/4,k[1]/4,(k[2]-1.)/4,(k[3]-1.)/4]
    z=torch.tensor(d.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device=z.device).contiguous()
    h,w=z.shape[-2:]
    K=z.new_tensor([[k[0],0.,k[2]+.5],[0.,k[1],k[3]+.5],[0.,0.,1.]])
    V=z.new_tensor(np.linalg.inv(pose))
    rows=[]
    for name,path in zip(("own","go"),paths,strict=True):
        cloud=scene(path)
        for sigma in ((.09,.09/16.)if level=="low"else (.09,)):
            counts=torch.zeros(12,device="cuda",dtype=torch.float64)
            for i in range(0,len(d),4):
                sl=slice(i,i+4)
                target=z[sl]
                result,alpha,meta=gsplat.rasterization(*cloud[:5],V[sl],K[None].repeat(len(target),1,1),w,h,
                   packed=False,near_plane=.05,eps2d=sigma,render_mode="RGB+ED",sh_degree=cloud[5],
                   backgrounds=K.new_full((len(target),3),.05))
                positions=torch.arange(h*w,device=z.device)[None].expand(len(target),-1).contiguous()
                details=selected(meta,cloud[3].contiguous(),positions).view(*target.shape,10)
                visible=alpha[...,0]>=.5
                mask=(target>=.30)&(target<=8.)
                error=result[...,3]-target
                ok=visible&mask
                correct=ok&(error.abs()<=.10)
                near=ok&(error<-.1)
                missing=mask&~visible
                tested=ok&((details[...,1]-result[...,3]).abs()>.001)
                peak=ok&((details[...,5]-target).abs()<=.10)
                median=mask&(details[...,9]>0)&((details[...,9]-target).abs()<=.10)
                c0=rgb[sl].float()-(result[...,:3]*255.).clamp(0.,255.).byte().float()
                vals=[mask,correct,near,missing,peak,median,tested,ok&(error.abs()<=.02),
                      mask&(alpha[...,0]>.1),ok&((details[...,0]-alpha[...,0]).abs()>.001),
                      ok&((details[...,2])>.1)]
                counts+=torch.stack([*(v.sum().double()for v in vals),c0.square().sum(dtype=torch.float64)])
            values=counts.tolist()
            row=dict(scene=s,resolution=level,field=name,width=w,variance=sigma,writes=len(T),points=len(cloud[0]))
            row.update(dict(zip(("valid","ok10","near","miss","peak","median","replay_depth","ok2",
                         "light_support","replay_alpha","broad","sse"),map(int,values),strict=True)))
            row.update(matrices)
            rows.append(row)
            print(s,level,name,sigma,row["ok10"]/row["valid"],row["miss"]/row["valid"])
    emit.save(f"source_replay_{level}_{s}",rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        compare(*sys.argv[1:])
    else:
        verify_group(ROOT,"returned_pose",6)
        tasks={k+"_"+s:(set(),"v7_worldcheck",[s,k],[f"results/source_replay_{k}_{s}.csv"])for s in PRIVATE for k in LEVELS}
        run("source_replay",tasks,2)
        emit.save("source_replay",[q for k in LEVELS for s in PRIVATE for q in read(ROOT/f"results/source_replay_{k}_{s}.csv")])
