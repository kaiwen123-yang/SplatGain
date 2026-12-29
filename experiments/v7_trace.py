"""After sealing v6: follow every previously fixed sample, never feed truth to a mapper."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from experiments.v4_sources import read,preload,legacy
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_reach import targets
from experiments.v5_packets import BANK,inputs
from experiments.v6_visibility import support
from splatgain.v5_wire import decode
from splatgain.v6_section import sample
from splatgain.v3z_edges import valid

SCENES=("vista","vista_new","vista_b3","office")
V6=Path(os.environ["SG_V6"])
TOTAL={3:1214,7:5870}


def frames(s):
    with legacy():
        from experiments.v3bx_score import prepare
        return prepare(s,"main")


def field(s,arm,stage="agree/direct"):
    d=V6/stage/"maps"/s
    path=d/(arm+".sgx")
    r,=[q for q in json.loads((d/"sealed.json").read_text())if q["arm"]==arm]
    assert sha(path)==r["field"]
    return decode(path.read_bytes())


def fixed(q,t,k,poses,z):
    if not len(t.pivots):
        return None
    ix,flags=support(t,q.pose,q.K,k,poses,z)
    rows=np.flatnonzero(flags[:,2])
    first=rows[np.unique(t.centers[rows],return_index=True)[1]]
    if not len(first):
        return None
    return ix[first],t.reference[first]


def source_hit(uv,depth,z,phase=False):
    """Measure *co-visible* support without conflating it with an actual image ridge."""
    if phase:
        z=z[:,1::4,1::4]
        uv=(uv-1)/4
    n,h,w=z.shape
    x,y=np.rint(uv).astype(int).transpose(3,0,1,2)
    valid_pixel=(x>=0)&(x<w)&(y>=0)&(y<h)&(depth>.1)
    p=y*w+x
    d=z[np.arange(n)[None,:,None],y.clip(0,h-1),x.clip(0,w-1)]/5000.
    ok=valid_pixel&(d>0)&(abs(d-depth)<=.03)
    compact=(np.diff(np.sort(p,axis=-1),axis=-1)>0).all(2)
    return ok.all(2)&compact,ok,d,p.clip(0,w*h-1)


def test(pred,ref):
    ok=valid(pred)&(abs(pred-ref)<=.10)
    contrast=np.minimum(pred[:,0],pred[:,2])-pred[:,1]>.1000001
    return ok.all(1),ok.all(1)&contrast


def attribution(ix,ref,q,sensor,k,poses,z,trace,r):
    y,x=np.divmod(ix,q.depth.shape[1])
    point=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(q.K).T*ref[...,None]
    world=point@q.pose[:3,:3].T+q.pose[:3,3]
    cam=(world[:,None]-poses[None,:,None,:3,3])@poses[None,:,:3,:3]
    depth=cam[...,2]
    uv=cam[...,:2]/np.maximum(depth[...,None],.01)*k[:2]+k[2:]
    together,ok,d,p=source_hit(uv,depth,z)
    low,lo,*_=source_hit(uv,depth,z,True)
    assert together.any(1).all()
    contrast=(d[:,:,[0,2]]-d[:,:,1:2]>.10).all(2)
    # Projected flanks must straddle the centre as well as being individually measured.
    offset=uv[:,:,[0,2]]-uv[:,:,1:2]
    reach=np.abs(offset).max(-1)
    opposed=(offset[:,:,0]*offset[:,:,1]).sum(-1)<0.
    same_scale=(reach<=r+1.).all(2)&opposed
    close=contrast&together
    n=len(poses)
    at=p[:,:,1]
    clip=lambda v:v.any(1)
    flags=dict(all3=clip(together),multi=together.sum(1)>=2,contrast=clip(close),
               straddle=clip(close&opposed),same_scale=clip(close&same_scale),
               low_center=clip(lo[:,:,1]),low_all=clip(low),
               no_sensor=np.full(len(ix),sensor is None))
    if sensor is None:
        pred=np.zeros_like(ref)
    else:
        pred=sensor.ravel()[ix]
    flags["sensor_depth"],flags["sensor_shape"]=test(pred,ref)
    # Level is the furthest verified transition reached by an exact centre.
    levels=trace["level"].reshape(n,-1)[np.arange(n)[None],at]
    code=trace["code"].reshape(n,-1)[np.arange(n)[None],at]
    for name,mask in (("joint",together),("any",ok[:,:,1])):
        for i,event in enumerate(("ridge","center","one","two","unique"),1):
            flags[name+"_"+event]=clip(mask&(levels>=i))
        flags[name+"_r3"]=clip(mask&(code>0)&(code<=4))
        flags[name+"_r7"]=clip(mask&(code>4))
    # Allow a proposal at a different source pixel if its actual reprojected centre
    # lands on the query centre. The depth gate uses the same camera z convention.
    from scipy.spatial import cKDTree
    xy=np.stack([x[:,1],y[:,1]],1)
    def match(g,key):
        pc=(g[:,:3].astype("d")-q.pose[:3,3])@q.pose[:3,:3]
        dots=pc@q.K.T
        mu=dots[:,:2]/dots[:,2:3].clip(.001)
        good=(pc[:,2]>.1)&(mu[:,0]>-8)&(mu[:,0]<q.depth.shape[1]+8)&(mu[:,1]>-8)&(mu[:,1]<q.depth.shape[0]+8)
        tree=cKDTree(mu[good])
        zz=pc[good,2]
        dist=np.full(len(ix),np.inf)
        for i,ids in enumerate(tree.query_ball_point(xy,4.)):
            inds=np.asarray(ids,dtype=int)
            inds=inds[abs(zz[inds]-ref[i,1])<=.03]
            if len(inds):
                dist[i]=np.linalg.norm(tree.data[inds]-xy[i],axis=-1).min()
        for j,v in enumerate((.71,1.5,3.)):
            flags[key+str(j)]=dist<=v
    for key in ("all","filtered","sent","packed","initial"):
        match(trace[key],key)
    return flags


@torch.inference_mode()
def witness(c,z,k,poses,g,s):
    meta={}
    extra,_=sample(c,z,k,poses,confirm=2,trace=meta)
    a={k:v.cpu().numpy()for k,v in meta.items()}
    level=np.zeros_like(z,dtype="u1")
    code=level.copy()
    loc=a["n"],a["y"],a["x"]
    good,views=a["counts"].T
    state=1+good+good*(views>=1)+good*(views>=2)
    assert np.array_equal(state==4,a["eligible"])
    state[a["selected"]]=5
    level[loc]=state
    code[loc]=a["code"]+1
    size=len(field(s,"safe"))
    packed=field(s,"twice")[size:]
    positions=extra.cpu().numpy()[:,:3]
    assert len(packed)==len(positions)
    if len(positions):
        assert np.max(abs(packed[:,:3]-positions))<.001
    return dict(level=level,code=code,all=a["xyz"],filtered=a["xyz"][a["eligible"]],
                sent=positions,packed=packed[:,:3],initial=g[g[:,10]>0,:3])


@torch.inference_mode()
def trace_scene(s):
    torch.set_num_threads(1)
    preload()
    c,z,k,poses,g=inputs(BANK/s)
    trace=witness(c,z,k,poses,g,s)
    d=ROOT/"trace"/s
    d.mkdir(parents=True,exist_ok=True)
    rows=[]
    evidence={ (int(t["index"]),int(t["radius"])):int(t["together3"])for t in read(V6/"results/visibility.csv")
              if t["scene"]==s and t["arm"]=="base"}
    for i,q,_,ctx,sensor,obj,_ in frames(s):
        for r in (3,7):
            t=targets(ctx[1][r],obj)
            pair=fixed(q,t,k,poses,z)
            if pair is None:
                assert not evidence.get((i,r),0)
                continue
            ix,ref=pair
            assert len(ix)==evidence[i,r]
            f=attribution(ix,ref,q,sensor,k,poses,z,trace,r)
            p=d/f"{i}_{r}.npz"
            np.savez_compressed(p,ix=ix,ref=ref,**f)
            rows.append(dict(scene=s,view=i,radius=r,n=len(ix),**{k:int(v.sum())for k,v in f.items()}))
    assert sum(r["n"]for r in rows)==sum(evidence.values())
    save("trace_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        trace_scene(sys.argv[1])
    else:
        run("trace",{s:(set(),"v7_trace",[s],["results/trace_"+s+".csv"]) for s in SCENES},4)
        rows=[r for s in SCENES for r in read(ROOT/"results"/("trace_"+s+".csv"))]
        for r,total in TOTAL.items():
            group=[q for q in rows if int(q["radius"])==r]
            assert sum(int(q["n"])for q in group)==total
        save("trace",rows)
