"""Forensic replay, including truth-conditioned diagnostics. Never used to build a map."""
import os
import sys
import numpy as np
import torch
from experiments.v7_trace import SCENES,TOTAL,frames,field,BANK,inputs,ROOT,test
from experiments.v4_queue import run,sha
from experiments.v4_sources import read,preload
from experiments.v4_controls import save
from splatgain.v3z_edges import valid

BASE=("compact","safe","axis","fill","twice")


def reconstruct(meta,g,ids,ref,n,old):
    """Use actual CUDA tile order and same opacity cutoff and stopping convention."""
    tile,w=meta["tile_size"],meta["width"]
    y,x=np.divmod(ids,w)
    blocks=y//tile*meta["isect_offsets"].shape[-1]+x//tile
    flat=meta["flatten_ids"].reshape(-1)
    start=np.append(meta["isect_offsets"].ravel(),len(flat))
    uv=meta["means2d"].reshape(-1,2)
    depth=meta["depths"].ravel()
    co=meta["conics"].reshape(-1,3)
    result=[]
    for i in range(0,len(ids),192):
        sl=slice(i,i+192)
        off=start[blocks[sl]]
        length=start[blocks[sl]+1]-off
        steps=np.arange(length.max()+1)[None]
        legal=steps<length[:,None]
        k=flat[np.where(legal,off[:,None]+steps,0)]
        dx=uv[k,0]-x[sl,None]-.5
        dy=uv[k,1]-y[sl,None]-.5
        cost=.5*(co[k,0]*dx**2+co[k,2]*dy**2)+co[k,1]*dx*dy
        a=np.minimum(.999,g[k,10]*np.exp(-np.maximum(cost,0.)))
        a=np.where(legal&(cost>=0)&(a>=1./255.),a,0.)
        trans=np.cumprod(1.-a,axis=1)
        mass=a*np.concatenate([np.ones_like(a[:,:1]),trans[:,:-1]],axis=1)*(trans>1.e-4)
        total=mass.sum(1)
        z=depth[k].astype("d")
        truth=ref[sl,None]
        close=abs(z-truth)<=.1
        front=z<truth-.1
        at=np.arange(len(k))
        ed=(mass*z).sum(1)/total.clip(min=1.e-10)
        def visible(t):
            return np.where(total>=.5,t,0.)
        def best(use):
            # The nearest reference depth is a feasibility diagnostic only.
            j=np.where(use,abs(z-truth),np.inf).argmin(1)
            return np.where(use.any(1),z[at,j],0.)
        back=1-np.prod(1-a*close,axis=1)
        clear_z=(mass*z*close).sum(1)/(mass*close).sum(1).clip(min=1.e-10)
        result.append(dict(ed=ed,alpha=total,centered=best((a>0)&(dx**2+dy**2<=1.)),
             max_weight=visible(z[at,mass.argmax(1)]),
             median=visible(z[at,(np.cumsum(mass,axis=1)>=.5*total[:,None]).argmax(1)]),
             candidate=best(a>0),effective=best(mass>=.05),dominant=best(mass>=.25),
             clear=np.where(back>=.5,clear_z,0.),back=back,
             supported=(mass*close).sum(1),front=(mass*front).sum(1),
             initial=(mass*front*(k<old)).sum(1),learned=(mass*front*(k>=old)*(k<n)).sum(1),
             inserted=(mass*front*(k>=n)).sum(1),new=(mass*close*(k>=n)).sum(1),
             leak=(mass*front*(dx**2+dy**2>1.)).sum(1),
             uncovered=(mass*(z>truth+.1)).sum(1)))
    return {k:np.concatenate([v[k] for v in result]) for k in result[0]}


def evaluate(name,pred,ref):
    band,shape=test(pred,ref)
    hit=valid(pred)&(abs(pred-ref)<=.10)
    sides=hit[:,[0,2]]
    gap=np.minimum(pred[:,0],pred[:,2])-pred[:,1]>.1000001
    cf=valid(pred).all(1)
    return dict(arm=name,n=len(ref),valid=int(cf.sum()),center=int(hit[:,1].sum()),
                 sides=int(sides.all(1).sum()),depth=int(band.sum()),gap=int((gap&cf).sum()),shape=int(shape.sum()),
                 fg_only=int((hit[:,1]&~sides.all(1)).sum()),bg_only=int((~hit[:,1]&sides.all(1)).sum()))


def variants(maps,raw):
    for a,g in maps.items():
        yield a,g
    for shrink in (.25,.5,.75):
        for what in ("old","new","both"):
            f=maps["twice"].copy()
            zone={"old":slice(0,raw),"new":slice(raw,None),"both":slice(None)}[what]
            f[zone,7:10]*=shrink
            yield what+str(int(100*shrink)),f


@torch.inference_mode()
def scene(s):
    from experiments.v3w_quality import planes
    import gsplat
    preload()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    dest=ROOT/"rays"/s
    dest.mkdir(exist_ok=True,parents=True)
    g=inputs(BANK/s)[-1]
    maps={a:field(s,a)for a in BASE[1:]}
    maps["compact"]=g
    n=len(maps["safe"])
    stages=[]
    diagnostics=[]
    for i,q,_,ctx,sensor,obj,_ in frames(s):
        data={}
        for r in TOTAL:
            p=ROOT/"trace"/s/f"{i}_{r}.npz"
            if p.exists():
                with np.load(p)as f:
                    data[r]=(f["ix"],f["ref"])
        if not data:
            continue
        h,w=q.depth.shape
        K=torch.tensor(q.K,device="cuda",dtype=torch.float)
        K[:2,2]+=.5
        view=K.new_tensor(np.linalg.inv(q.pose))
        for a,cloud in variants(maps,n):
            image,alpha,meta=gsplat.rasterization(*planes(torch.from_numpy(cloud).cuda())[:5],
                 view[None],K[None],w,h,packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
            ed=image[0,:,:,3].cpu().numpy()
            op=alpha[0,:,:,0].cpu().numpy()
            if a=="twice":
                info={k:meta[k].cpu().numpy()if torch.is_tensor(meta[k])else meta[k]
                      for k in ("tile_size","width","isect_offsets","flatten_ids","means2d","conics","depths")}
            for r,(ix,ref) in data.items():
                header=dict(scene=s,view=i,radius=r)
                pred=np.where(op>=.5,ed,0).ravel()[ix].astype("d")
                stages.append(dict(**header,**evaluate(a,pred,ref)))
                if a!="twice":
                    continue
                val=reconstruct(info,cloud,ix.ravel(),ref.ravel(),n,len(g))
                val={k:v.reshape(-1,3)for k,v in val.items()}
                error=abs(val["ed"]-ed.ravel()[ix])
                assert np.max(error)<1.e-4
                assert np.max(abs(val["alpha"]-op.ravel()[ix]))<1.e-4
                for key in ("max_weight","median","candidate","centered","effective","dominant","clear"):
                    stages.append(dict(**header,**evaluate(key,val[key],ref)))
                # Sensitivity to a single translation of the whole section, never used in inference.
                for extent in (1,2,4):
                    acc=np.zeros(len(ix),bool)
                    y,x=np.divmod(ix,w)
                    depth=np.where(op>=.5,ed,0)
                    for u in range(-extent,extent+1):
                        for v in range(-extent,extent+1):
                            legal=((x+u>=0)&(y+v>=0)&(x+u<w)&(y+v<h)).all(1)
                            shifted=depth[(y+v).clip(0,h-1),(x+u).clip(0,w-1)]
                            acc|=legal&test(shifted,ref)[1]
                    val["shift"+str(extent)]=acc
                np.savez_compressed(dest/f"{i}_{r}.npz",**val)
                bad=(abs(pred-ref)>.10)|~valid(pred)
                for role,sel in (("center",[1]),("flank",[0,2])):
                    z={k:v[:,sel].ravel()for k,v in val.items() if v.ndim==2}
                    failed=bad[:,sel].ravel()
                    have=z["back"]>=.5
                    blocked=z["front"]>=.5
                    info2=dict(count=len(have),wrong=int(failed.sum()),max_error=float(error.max()),
                          lacking=int((failed&~have).sum()),occluded=int((failed&have&blocked).sum()),
                          mixed=int((failed&have&~blocked).sum()),visible_band=int((z["supported"]>=.5).sum()),
                          shadow=int(blocked.sum()),added=int((z["new"]>.05).sum()),
                          **{"mass_"+k:z[k].sum()for k in ("front","leak","initial","learned","inserted","uncovered","supported")})
                    diagnostics.append(dict(**header,role=role,**info2,
                          **{"shift"+str(k):int(val["shift"+str(k)].sum()) if role=="center"else 0 for k in (1,2,4)}))
    save("rays_"+s,stages)
    save("opacity_"+s,diagnostics)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        scene(sys.argv[1])
    else:
        run("rays",{s:(set(),"v7_rays",[s],[f"results/{k}_{s}.csv"for k in ("rays","opacity")])for s in SCENES},4)
        for k in ("rays","opacity"):
            save(k,[r for s in SCENES for r in read(ROOT/"results"/(k+"_"+s+".csv"))])
