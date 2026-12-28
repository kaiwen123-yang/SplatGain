"""Post-seal attribution of failed object depth sections, using renderer-sorted contributors."""
from collections import Counter
from pathlib import Path
import json
import os
import sys
import numpy as np
import torch
from experiments.v4_queue import ROOT,run,sha
from experiments.v4_controls import save
from experiments.v4_sources import SCAN,read,preload
from experiments.v4_reach import targets
from experiments.v4_read import samples
from experiments.v5_data import BANK
from splatgain.v3af_shape import paired
from splatgain.v3x_compact import unpack
from splatgain.v5_wire import decode

GROUPS=("base","v5","aligned","average","pooled","noextra","thin","retain")
V5=Path(os.environ["SG_V5"])


def load(s,name):
    if name=="base":
        p=BANK/s/"seed.sg16"
        assert sha(p)==json.loads((p.parent/"seal.json").read_text())["files"][p.name]
        return unpack(p.read_bytes())
    d=V5/"competitive/maps"/s if name=="v5" else ROOT/"maps"/s
    key=("joint" if name=="v5"else name)+"_11"
    r,=[q for q in json.loads((d/"sealed.json").read_text())if q["arm"]==key]
    p=d/(key+".sgx")
    assert sha(p)==r["field"]
    return decode(p.read_bytes())


def line(meta,g,n,ids,truth,opacity,ed):
    tile=meta["tile_size"]
    width=meta["width"]
    y,x=np.divmod(ids,width)
    block=(y//tile)*meta["isect_offsets"].shape[-1]+x//tile
    flat=meta["flatten_ids"].reshape(-1)
    offsets=np.append(meta["isect_offsets"].ravel(),len(flat))
    mu=meta["means2d"].reshape(-1,2)
    co=meta["conics"].reshape(-1,3)
    depth=meta["depths"].reshape(-1)
    sums=Counter()
    continuous=0.
    # For each pixel, reconstruct transmittance from exact tile/depth ordering.
    for start in range(0,len(ids),192):
        sub=slice(start,start+192)
        begin=offsets[block[sub]]
        length=offsets[block[sub]+1]-begin
        steps=np.arange(length.max()+1)[None]
        active=steps<length[:,None]
        if not len(flat):
            raise ValueError("empty field at reference")
        k=flat[np.where(active,begin[:,None]+steps,0)]
        dx=mu[k,0]-(x[sub,None]+.5)
        dy=mu[k,1]-(y[sub,None]+.5)
        v=.5*(co[k,0]*dx**2+co[k,2]*dy**2)+co[k,1]*dx*dy
        a=np.minimum(.999,g[k,10]*np.exp(-np.maximum(v,0.)))
        a=np.where(active&(v>=0)&(a>=1./255.),a,0.)
        trans=np.cumprod(1.-a,axis=1)
        mass=a*np.concatenate([np.ones_like(a[:,:1]),trans[:,:-1]],axis=1)*(trans>1.e-4)
        total=mass.sum(1)
        fitted=(mass*depth[k]).sum(1)/total.clip(min=1.e-10)
        ref=truth[sub,None]
        inband=abs(depth[k]-ref)<=.10
        relevant=(inband&(a>0)).any(1)
        near=((depth[k]<ref-.1)*mass).sum(1)
        useful=(inband*mass).sum(1)
        before=(inband*(k<n)*mass).sum(1)
        after=(inband*(k>=n)*mass).sum(1)
        target=ids[sub]
        error=abs(ed.ravel()[target]-fitted)
        visible=opacity.ravel()[target]>=.5
        sums.update(dict(n=len(target),no_support=int((~relevant).sum()),
                 weak=int((relevant&(useful<.1)).sum()),dominant=int((useful>=.5).sum()),
                 nearer=int((near>=.5).sum()),old=int((before>=.1).sum()),new=int((after>=.1).sum()),
                 transparent=int((~visible).sum()),mismatch=int((visible&(error>1.e-4)).sum()),
                 band_mass=float(useful.sum()),near_mass=float(near.sum())))
        continuous=max(continuous,float(np.max(np.where(visible,error,0))))
    return sums,continuous


@torch.inference_mode()
def scene(s):
    import gsplat
    from experiments.v3w_quality import planes
    torch.set_num_threads(1)
    preload()
    frames=list(samples(s,"main"))
    out=[]
    n=len(load(s,"base"))
    for name in GROUPS:
        g=load(s,name)
        cloud=planes(torch.from_numpy(g).cuda())
        acc={}; maxerr={}
        for i,T,c,d,K,geo,ctx,obj in frames:
            k=torch.tensor(K,dtype=torch.float,device="cuda")
            k[:2,2]+=.5
            view=torch.tensor(np.linalg.inv(T),device="cuda",dtype=torch.float)
            color,a,meta=gsplat.rasterization(*cloud[:5],view[None],k[None],d.shape[1],d.shape[0],
                      packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
            converted={t:meta[t].cpu().numpy() if torch.is_tensor(meta[t])else meta[t]
                       for t in ("width","tile_size","isect_offsets","flatten_ids","depths","means2d","conics")}
            alpha=a[0,:,:,0].cpu().numpy()
            ed=color[0,:,:,3].cpu().numpy()
            for radius in (3,7):
                t=targets(ctx[1][radius],obj)
                if not len(t.pivots):
                    continue
                sides=np.unique(np.concatenate([t.pivots[t.centers]+v*t.steps for v in (-1,1)]))
                actual=paired(t,np.where(alpha>=.5,ed,0.),relaxed=True)
                for role,ids in (("center",t.pivots),("flank",sides)):
                    values,err=line(converted,g,n,ids,d.ravel()[ids],alpha,ed)
                    if role=="center":
                        values.update(actual)
                    key=radius,role
                    acc.setdefault(key,Counter()).update(values)
                    maxerr[key]=max(maxerr.get(key,0.),err)
        for (r,k),v in acc.items():
            out.append(dict(scene=s,arm=name,radius=r,role=k,max_error=maxerr[r,k],
                **{a:v[a] for a in ("n","no_support","weak","dominant","nearer","old","new","transparent",
                    "mismatch","band_mass","near_mass","center","three_depth","three_shape","three_shift2")}))
    if not out:
        out=[dict(scene=s,arm="absent")]
    save("layers_"+s,out)


if __name__=="__main__":
    if sys.argv[1:]:
        scene(sys.argv[1])
    else:
        run("layers",{s:(set(),"v6_depth",[s],["results/layers_"+s+".csv"])for s in SCAN[1:]},3)
        rows=[r for s in SCAN[1:]for r in read(ROOT/"results"/("layers_"+s+".csv")) if r["arm"]!="absent"]
        for a in GROUPS:
            for i in (3,7):
                group=[r for r in rows if r["arm"]==a and int(r["radius"])==i and r["role"]=="center"]
                assert sum(int(r["n"])for r in group)==(2330 if i==3 else 11599)
        save("layers",rows)
