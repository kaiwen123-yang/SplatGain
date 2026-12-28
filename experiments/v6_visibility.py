"""Post-seal only. Can a query profile be verified by raw writing views?"""
import json
import os
import sys
import numpy as np
import torch
from experiments.v4_sources import SCAN,preload,read
from experiments.v4_read import samples
from experiments.v4_reach import targets
from experiments.v4_queue import run,sha,ROOT
from experiments.v4_controls import save
from experiments.v5_packets import inputs,BANK
from splatgain.v5_wire import decode
from splatgain.v3z_edges import valid
from splatgain.v3af_shape import paired

FIELDS={"base":None,"route_11":"route","safe":"section/direct","combined":"section/direct","strong":"section/direct"}


def support(t,T,K,k,poses,z):
    index=t.pivots[t.centers,None]+t.steps[:,None]*np.arange(-1,2)
    y,x=np.divmod(index,t.shape[1])
    xyz=np.stack([x,y,np.ones_like(y)],-1)@np.linalg.inv(K).T*t.reference[...,None]
    xyz=xyz@T[:3,:3].T+T[:3,3]
    flags=[]
    fx,fy,cx,cy=k
    h,w=z.shape[1:]
    for start in range(0,len(xyz),512):
        world=xyz[start:start+512,None]-poses[None,:,None,:3,3]
        camera=world@poses[None,:,:3,:3]
        depth=camera[...,2]
        px=np.rint(camera[...,0]*fx/np.maximum(depth,.01)+cx).astype(int)
        py=np.rint(camera[...,1]*fy/np.maximum(depth,.01)+cy).astype(int)
        inside=(px>=0)&(px<w)&(py>=0)&(py<h)&(depth>.1)
        observed=z[np.arange(len(z))[None,:,None],py.clip(0,h-1),px.clip(0,w-1)]/5000.
        pixels=py*w+px
        distinct=(np.diff(np.sort(pixels,axis=-1),axis=-1)>0).all(-1)
        delta=np.where(inside&(observed>0),abs(observed-depth),np.inf)
        allclose=(delta<=.03).all(-1)&distinct
        loose=(delta<=.10).all(-1)&distinct
        flags.append(np.stack([(delta[:,:,1]<=.03).any(1),(delta<=.03).any(1).all(-1),
             allclose.any(1),(allclose.sum(1)>=2),loose.any(1),
             (allclose&(np.minimum(observed[...,0],observed[...,2])-observed[...,1]>.10)).any(1)],-1))
    return index,np.concatenate(flags)


def collapse(t,hit):
    out=np.zeros(len(t.pivots),bool)
    out[t.centers[hit]]=True
    return out


@torch.inference_mode()
def scene(s):
    from experiments.eth_maps import draw,planes
    torch.set_num_threads(1)
    preload()
    _,z,k,poses,base=inputs(BANK/s)
    maps={}
    for a,folder in FIELDS.items():
        if folder is None:
            g=base
        else:
            d=ROOT/folder/"maps"/s
            rec,=[q for q in json.loads((d/"sealed.json").read_text()) if q["arm"]==a]
            p=d/(a+".sgx")
            assert sha(p)==rec["field"]
            g=decode(p.read_bytes())
        maps[a]=planes(torch.from_numpy(g).cuda())
    rows=[]
    for i,T,c,d,K,geo,ctx,obj in samples(s,"main"):
        depths={a:draw(f,T,K,d.shape)[1]for a,f in maps.items()}
        for r in (3,7):
            t=targets(ctx[1][r],obj)
            if not len(t.pivots):
                continue
            index,flags=support(t,T,K,k,poses,z)
            names=["center3","each3","together3","twice3","together10","contrast3"]
            common=dict(scene=s,index=i,radius=r,n=len(t.pivots),
                        **{name:int(collapse(t,v).sum())for name,v in zip(names,flags.T,strict=True)})
            for arm,img in depths.items():
                test=img.ravel()[index].astype("d")
                band=valid(test).all(1)&(np.abs(test-t.reference)<=.10).all(1)
                gap=np.minimum(test[:,0],test[:,2])-test[:,1]
                good=band&(gap>.1000001)
                actual=paired(t,img,relaxed=False)
                assert collapse(t,good).sum()==actual["three_shape"]
                rows.append(dict(**common,arm=arm,depth=actual["three_depth"],shape=actual["three_shape"],
                      shape_same=int(collapse(t,good&flags[:,2]).sum()),
                      shape_loose=int(collapse(t,good&flags[:,4]).sum()),
                      gap5=int(collapse(t,band&(gap>.05)).sum()),
                      gap_positive=int(collapse(t,band&(gap>0)).sum())))
    save("vis_"+s,rows or [dict(scene=s,arm="absent")])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        scene(sys.argv[1])
    else:
        run("visibility",{s:(set(),"v6_visibility",[s],["results/vis_"+s+".csv"]) for s in SCAN[1:]},3)
        rows=[r for s in SCAN[1:]for r in read(ROOT/"results"/("vis_"+s+".csv"))if r["arm"]!="absent"]
        for a in FIELDS:
            for rad,total in ((3,2330),(7,11599)):
                group=[q for q in rows if q["arm"]==a and int(q["radius"])==rad]
                assert sum(int(q["n"])for q in group)==total
        save("visibility",rows)
