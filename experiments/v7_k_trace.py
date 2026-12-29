"""Audit which of the fixed profiles reached the sensor-only tiles. No query features leave scoring."""
import sys
import os
import torch
import numpy as np
from experiments.v7_virtual_trace import reference
from experiments.v7_aperture_packet import sensors,SCENES,packet,setup,ROOT,emit,run,read
from experiments.v7_aperture_fit import restore
from experiments.v5_summary import verify_group
from splatgain.v7_aperture_action import predict,choose,probability
from splatgain.v7_virtual import intermediate


def trace(q,ix,ref,k,Q,r,info):
    h,w=q.depth.shape
    y,x=np.divmod(ix,w)
    ray=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(q.K).T
    world=(ray*ref[...,None])@q.pose[:3,:3].T+q.pose[:3,3]
    camera=(world[:,None]-Q[None,:,None,:3,3])@Q[None,:,:3,:3]
    z=camera[...,2]
    uv=camera[...,:2]/z[...,None].clip(.01)*k[:2]+k[2:]
    valid=(z>.10)&(uv[...,0]>=-.49)&(uv[...,0]<w-.51)&(uv[...,1]>=-.49)&(uv[...,1]<h-.51)
    u,v=np.rint(uv).astype(int).transpose(3,0,1,2)
    ids=v.clip(0,h-1)*w+u.clip(0,w-1)
    distinct=(np.diff(np.sort(ids,-1),axis=-1)>0).all(-1)
    delta=uv[:,:,[0,2]]-uv[:,:,1:2]
    local=valid.all(-1)&distinct&((delta[:,:,0]*delta[:,:,1]).sum(-1)<0.)&(abs(delta).max((2,3))<=r+1.)
    # All diagnostics use uncorrected intermediate cameras, where selection took place.
    site=info[np.arange(len(Q))[None,:,None],ids]
    center=site[:,:,1]
    sampled=local&(center[...,0]>0.)
    all_sites=sampled&(site[...,0]>0.).all(2)
    near=site[...,1]
    far=site[...,2]
    active=(near>=.3)&(far>near+.1)
    any_depth=(abs(near-z)<=.1)|((abs(far-z)<=.1)&active)
    layers=all_sites&any_depth.all(-1)
    side=site[:,:,[0,2]]
    close=z[:,:,[0,2]]
    f,z2=side[...,1],side[...,2]
    high=f>center[...,1:2]+.1
    chosen=np.where(high,f,z2)
    height=(chosen>center[...,1:2]+.1).all(2)
    matches=layers&(abs(center[...,1]-z[:,:,1])<=.1)&height&(abs(chosen-close)<=.1).all(2)
    correct=matches&(center[...,3]>.32)
    confident=correct&(np.where(high,side[...,3],side[...,4])>.085).all(-1)
    offset=ids[:,:,[0,2]]-ids[:,:,1:2]
    aligned=(offset[...,0]==-offset[...,1])&np.isin(abs(offset[...,0]),[r,r*w,r*w-r,r*w+r])
    grid=confident&aligned
    hit=grid&(center[...,5]>0.)
    planned=sampled&(center[...,5]>0.)
    # These are intersections, not a requirement that *all* successful pixels were directly targeted.
    return {k:int(t.any(1).sum())for k,t in dict(local=local,selected_center=sampled,selected_all=all_sites,
           supported=layers,correct_choice=matches,pass_center=correct,pass_sides=confident,grid=grid,
           selected_direction_or_other=hit,any_selected_direction=planned,center_possible=sampled&(abs(center[...,1]-z[:,:,1])<=.1),
           selected_1=local&(site[...,0]>0.).any(2),selected_both_sides=local&(side[...,0]>0.).all(2)).items()}


@torch.inference_mode()
def examine(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.048)
    d,rgb,k,T,g,base,raw=sensors(s)
    h,w=d.shape[1:]
    Q=intermediate(T)
    b=packet(s,"middle")
    network,tag=restore("joint",11)
    result=predict(network,b)
    p,fg,bg=probability(b,result)
    n=len(Q)
    info=np.zeros((n,h*w,6),dtype="f")
    values=torch.stack([torch.ones_like(fg),p[...,2],p[...,5],fg,bg],-1)
    info[np.arange(n)[:,None],b["px"].long().flatten(1).cpu().numpy(),:5]=values.flatten(1,2).cpu().numpy()
    planned={}
    for r in (3,7):
        f,ids,_,weights=choose(b,result,h,w,"both")
        good=torch.isin((ids[:,1]-ids[:,0]).abs(),ids.new_tensor([r,r*w,r*w+r,r*w-r]))
        planned[r]=f[good].cpu().numpy(),ids[good,1].cpu().numpy()
    rows=[]
    for i,r,q,ix,ref in reference(s):
        info[...,5]=0.
        f,addr=planned[r]
        info[f,addr,5]=1.
        rows.append(dict(scene=s,view=i,radius=r,n=len(ix),**trace(q,ix,ref,k,Q,r,info)))
    emit.save("k_trace_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        assert sys.argv[1]in SCENES
        examine(sys.argv[1])
    else:
        verify_group(ROOT,"aperture_field_11",16)
        verify_group(ROOT,"assay_aperture_field_11",4)
        run("k_trace",{s:(set(),"v7_k_trace",[s],[f"results/k_trace_{s}.csv"])for s in SCENES},2)
        emit.save("k_trace",[q for s in SCENES for q in read(ROOT/f"results/k_trace_{s}.csv")])
