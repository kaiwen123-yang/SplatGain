"""Trace the fixed query positions through image-wide nominations after all eight maps have been sealed."""
import os
import sys
import torch
import numpy as np
from experiments.v7_map import ROOT,run,read,emit
from experiments.v7_virtual_trace import reference
from experiments.v7_halo_field import folder
from experiments.v7_halo_grid import CASES,STAGE
from experiments.v7_halo_input import SCENES,PATH
from experiments.v7_trace import inputs,BANK
from splatgain.v7_virtual import intermediate
from experiments.v5_summary import verify_group


def local(q,r,ix,ref,k,Q):
    h,w=q.depth.shape
    y,x=np.divmod(ix,w)
    point=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(q.K).T*ref[...,None]
    world=point@q.pose[:3,:3].T+q.pose[:3,3]
    cam=(world[:,None]-Q[None,:,None,:3,3])@Q[None,:,:3,:3]
    z=cam[...,2]
    uv=cam[...,:2]/np.maximum(z[...,None],.01)*k[:2]+k[2:]
    valid=((z>.10)&(uv[...,0]>=-.49)&(uv[...,0]<w-.51)&(uv[...,1]>=-.49)&(uv[...,1]<h-.51)).all(2)
    u,v=np.rint(uv).astype(int).transpose(3,0,1,2)
    ids=v.clip(0,h-1)*w+u.clip(0,w-1)
    offset=uv[:,:,[0,2]]-uv[:,:,1:2]
    opposed=(offset[:,:,0]*offset[:,:,1]).sum(2)<0.
    near=np.abs(offset).max((2,3))<=r+1.
    distinct=(np.diff(np.sort(ids,-1),axis=-1)>0).all(-1)
    i,f=np.nonzero(valid&opposed&near&distinct)
    return i,f,ids[i,f],z[i,f]


def evaluate(s):
    torch.set_num_threads(1)
    data=torch.load(PATH/s/"sensor.pt",mmap=True,map_location="cpu",weights_only=True).numpy()
    nominated=torch.load(folder(s)/"nominated.pt",map_location="cpu",weights_only=True)
    b,h,w,_=data.shape
    _,_,k,T,_=inputs(BANK/s)
    Q=intermediate(T)
    assert b==len(Q) and tuple(nominated)==CASES
    rays={}
    for name,(f,ix)in nominated.items():
        f=f.numpy()
        ix=ix.numpy()
        addr=f*h*w+ix[:,1]
        order=np.argsort(addr,kind="stable")
        rays[name]=(addr[order],ix[order])
    out=[]
    for j,r,q,ix,ref in reference(s):
        idx,v,ids,z=local(q,r,ix,ref,k,Q)
        point=v*h*w+ids[:,1]
        for tag,(addr,chosen)in rays.items():
            lower=addr.searchsorted(point,"left")
            upper=addr.searchsorted(point,"right")
            start=dict(scene=s,view=j,radius=r,arm=tag,n=len(ix),local=len(np.unique(idx)))
            selected=(lower<upper)
            if len(lower):
                assert (upper-lower).max()<=4
            events=[set()for _ in range(5)]
            for n in range(4):
                ok=lower+n<upper
                if not ok.any():
                    continue
                target=chosen[lower[ok]+n]
                truth=ids[ok]
                qx,qy=target%w,target//w
                tx,ty=truth%w,truth//w
                dist=lambda a,c:np.maximum(np.abs(qx-a),np.abs(qy-c)).max(1)
                a=dist(tx,ty)
                bwd=dist(tx[:,::-1],ty[:,::-1])
                e=np.minimum(a,bwd)
                p=data.reshape(len(Q),-1,16)[v[ok,None],target]
                depth=p[...,0].astype("d")
                depth[:,[0,2]]=np.where(p[:,[0,2],0]>p[:,1:2,0]+.1,p[:,[0,2],0],p[:,[0,2],1])
                expected=np.where((a<=bwd)[:,None],z[ok],z[ok,::-1])
                match=((np.abs(depth-expected)<=.10)&(depth>=.30)&(depth<=8.)).all(-1)
                for bucket,flag in zip(events,(e==0,e<=1,e<=2,(e<=1)&match,(e==0)&match),strict=True):
                    bucket.update(idx[ok][flag])
            out.append(dict(**start,center=len(np.unique(idx[selected])),
                            **dict(zip(("same","one","two","one_band","same_band"),map(len,events),strict=True))))
    emit.save("halo_trace_"+s,out)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        assert sys.argv[1]in SCENES
        evaluate(sys.argv[1])
    else:
        verify_group(ROOT,STAGE,16)
        verify_group(ROOT,"assay_"+STAGE,4)
        run("halo_trace",{s:(set(),"v7_halo_trace",[s],[f"results/halo_trace_{s}.csv"])for s in SCENES},2)
        emit.save("halo_trace",[t for s in SCENES for t in read(ROOT/f"results/halo_trace_{s}.csv")])
