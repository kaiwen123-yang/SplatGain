"""Post-seal local feasibility. Deliberately produces no fitted fields, opacity tables or reusable interventions."""
import os
import sys
import numpy as np
import torch
from experiments.v7_trace import frames,field,inputs,BANK,SCENES,TOTAL,ROOT
from experiments.v7_barrier import previous
from experiments.v4_sources import preload,read
from experiments.v4_queue import run
from experiments.v4_controls import save
from experiments.v7_envelope import absorption,limits,hits,feasible,intensity

CHOICES=("v6","protected","candidate","G","limited","direction")


def fields(s):
    yield "v6",field(s,"twice")
    for label,stage,arm in (("protected","route_eval","protected"),("candidate","route_eval","enriched"),
                             ("G","route_eval","joint_11"),("limited","renew","posterior_care"),
                             ("direction","slope","forward")):
        yield label,previous(s,"direct",stage,arm)[0]


def extract(meta,g,pixel):
    h,w=pixel.shape
    y,x=np.divmod(pixel.flatten(),meta["width"])
    tile=meta["tile_size"]
    cell=(y//tile)*meta["isect_offsets"].shape[-1]+x//tile
    flat=meta["flatten_ids"].reshape(-1)
    head=np.append(meta["isect_offsets"].ravel(),len(flat))
    begin=head[cell]
    length=head[cell+1]-begin
    mask=np.arange(max(1,int(length.max())))[None,:]
    terms=mask<length[:,None]
    ids=flat[np.where(terms,begin[:,None]+mask,0)]
    center=meta["means2d"].reshape(-1,2)[ids]
    kernel=meta["conics"].reshape(-1,3)[ids]
    a=center[...,0]-x[:,None]-.5
    b=center[...,1]-y[:,None]-.5
    energy=.5*(kernel[...,0]*a*a+kernel[...,2]*b*b)+kernel[...,1]*a*b
    footprint=np.exp(-np.maximum(energy,0.))
    peak=g[ids,10]
    keep=terms&(energy>=-1.e-7)&(footprint*peak>=1./255.-2.e-6)
    # Retain order even when several atoms have equal depth.
    rows,cols=np.nonzero(keep)
    slot=(np.cumsum(keep,axis=1)-1)[rows,cols]
    size=max(1,int(keep.sum(-1).max()))
    def pack(value):
        out=np.zeros((len(y),size),value.dtype)
        out[rows,slot]=value[rows,cols]
        return out.reshape(h,w,size)
    return pack(ids),pack(footprint),pack(meta["depths"].ravel()[ids].astype("d"))


def gradient(ratio,index,base,z,ref):
    """Analytical derivative before raster thresholds. A proposal only; hits are checked after quantization."""
    a=np.minimum(.999,base*ratio[index])
    trans=np.cumprod(1.-a,axis=-1)
    initial=np.concatenate([np.ones_like(trans[...,:1]),trans[...,:-1]],axis=-1)
    x=initial*a*z
    mass=(1.-trans[...,-1])
    moment=x.sum(-1)
    depth=moment/np.maximum(mass,.08)
    tail=moment[...,None]-x.cumsum(-1)
    dz=initial*z-tail/(1.-a)
    da=trans[...,-1:]/(1.-a)
    change=(dz-depth[...,None]*da)/np.maximum(mass[...,None],.08)
    error=depth-ref
    pull=(np.sign(error)*np.maximum(np.abs(error)-.07,0.)+.025*error).clip(-1.,1.)
    gap=(depth[:,1:2]+.115-depth[:,[0,2]]).clip(0.,1.)
    pull[:,[0,2]]-=.65*gap
    pull[:,1]+=.65*gap.sum(-1)
    derivative=base*(change*pull[...,None]-1.25*da*np.maximum(.56-mass[...,None],0.))
    return np.bincount(index.ravel(),weights=derivative.ravel(),minlength=len(ratio))


def witness(ids,foot,z,g,ref,enabled):
    # The same atom within a triple has exactly one update, even if it appears on all three rays.
    # Different triples are independent feasibility problems. No inferred coefficients are exported.
    key=np.arange(len(ids),dtype=np.int64)[:,None,None]*len(g)+ids
    distinct,back=np.unique(key,return_inverse=True)
    back=back.reshape(ids.shape)
    original=g[distinct%len(g),10].astype("d")
    mass=original[back]*foot
    change=enabled[distinct%len(g)]
    def attempt(t):
        peak=np.rint(original*t*255.)/255.
        v,a=intensity(peak[back]*foot,z)
        return hits(v,a,ref,.0001)
    first=np.ones_like(original)
    found=attempt(first)
    if found.all()or not change.any():
        return found
    same=abs(z-ref[...,None])<=.07
    agree=np.bincount(back.ravel(),weights=(same*mass).ravel(),minlength=len(first))
    total=np.bincount(back.ravel(),weights=mass.ravel(),minlength=len(first))
    likely=.02+.98*agree/np.maximum(total,1.e-7)
    for start in (likely,first):
        current=np.where(change,start,1.)
        m=np.zeros_like(first)
        v=np.zeros_like(first)
        found|=attempt(current)
        for j in range(1,97):
            gr=gradient(current,back,mass,z,ref)
            m=.9*m+.1*gr
            v=.99*v+.01*gr*gr
            rate=(.103 if j<=56 else .035)*((1.-.99**j)**.5)/(1.-.9**j)
            current=np.where(change,np.clip(current-rate*m/(np.sqrt(v)+1.e-7),0.,1.),1.)
            if j%4==0:
                found|=attempt(current)
            if found.all():
                break
        if found.all():
            break
    return found


def analyse(meta,g,ix,ref,ed,opacity,old,full):
    observations=[]
    for lo in range(0,len(ix),128):
        pixels=ix[lo:lo+128]
        target=ref[lo:lo+128]
        ids,h,z=extract(meta,g,pixels)
        alpha=h*g[ids,10]
        trial,level=intensity(alpha,z)
        observed=ed.ravel()[pixels].astype("d")
        coverage=opacity.ravel()[pixels].astype("d")
        diff=np.maximum(np.max(np.abs(trial-observed)*(coverage>.01)),np.max(np.abs(level-coverage)))
        assert diff<.0001,diff
        original=hits(observed,coverage,target)
        cap=np.minimum(.999,alpha+(h>0)*2.e-6)
        possible=feasible(cap,z,target,.0001)
        assert not (original&~possible["envelope"]).any()
        row=dict(original=original,**possible)
        if full:
            # These are sufficient examples for one local triple at a time, not one simultaneous map.
            masks=(np.arange(len(g))<old,np.arange(len(g))>=old,np.ones(len(g),bool))
            for label,enabled in zip(("old","rest","joint"),masks,strict=True):
                test=possible["envelope"]&~original
                selected=original.copy()
                if test.any():
                    selected[test]=witness(ids[test],h[test],z[test],g,target[test],enabled)
                row[label]=selected
            row["witness"]=row["joint"]|row["old"]|row["rest"]
            row["need_old"]=row["old"]&~row["rest"]
            row["need_rest"]=row["rest"]&~row["old"]
        observations.append((len(target),{k:int(v.sum())for k,v in row.items()},float(diff)))
    return dict(n=len(ix),max_error=max(d for n,t,d in observations),
              **{k:sum(t[k]for n,t,d in observations)for k in observations[0][1]})


@torch.inference_mode()
def scene(s):
    from experiments.v3w_quality import planes
    import gsplat
    assert s in SCENES
    preload()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.07)
    rows=[]
    old=len(inputs(BANK/s)[-1])
    probes=list(frames(s))
    for arm,g in fields(s):
        assert old<=len(g)
        for i,q,*_ in probes:
            items={}
            for r in TOTAL:
                p=ROOT/"trace"/s/f"{i}_{r}.npz"
                if p.exists():
                    with np.load(p)as data:
                        if len(data["ix"]):
                            items[r]=(data["ix"],data["ref"])
            if not items:
                continue
            K=torch.tensor(q.K,device="cuda",dtype=torch.float32)
            K[:2,2]+=.5
            h,w=q.depth.shape
            V=K.new_tensor(np.linalg.inv(q.pose))
            image,opacity,raw=gsplat.rasterization(*planes(torch.as_tensor(g,device="cuda"))[:5],V[None],K[None],w,h,
                      packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
            meta={key:raw[key].cpu().numpy()if torch.is_tensor(raw[key])else raw[key]
               for key in ("tile_size","width","isect_offsets","flatten_ids","means2d","conics","depths")}
            for r,(ix,ref)in items.items():
                summary=analyse(meta,g,ix,ref,image[0,...,3].cpu().numpy(),opacity[0,...,0].cpu().numpy(),old,r==3)
                rows.append(dict(scene=s,arm=arm,view=i,radius=r,**summary))
        print(s,arm,len(rows),flush=True)
    # Keep untested radius-7 constructive checks blank, in an unambiguous rectangular table.
    fields_used=sorted(set().union(*(q.keys()for q in rows)))
    save("capacity_"+s,[{k:r.get(k,"")for k in fields_used}for r in rows])


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        scene(sys.argv[1])
    else:
        run("capacity",{s:(set(),"v7_capacity",[s],[f"results/capacity_{s}.csv"])for s in SCENES},3)
        save("capacity",[r for s in SCENES for r in read(ROOT/f"results/capacity_{s}.csv")])
