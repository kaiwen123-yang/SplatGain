"""Recheck v6 target identities by homogeneous projection and measure view parallax."""
import os
import sys
import numpy as np
from experiments.v7_trace import SCENES,TOTAL,frames,targets,BANK,inputs,ROOT,test
from experiments.v4_queue import run
from experiments.v4_sources import read
from experiments.v4_controls import save


def project(points,depth,K,T,k,poses,z):
    """Column homogeneous solve. Independent of v6's row-vector camera implementation."""
    fx,fy,cx,cy=k
    A=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    loc=np.linalg.solve(K,points.reshape(-1,3).T)*depth.ravel()
    world=T@np.vstack([loc,np.ones(loc.shape[1])])
    views=np.linalg.inv(poses)@world
    images=A@views[:,:3]
    dz=images[:,2].reshape(len(z),-1,3)
    uv=images[:,:2].transpose(0,2,1).reshape(len(z),-1,3,2)/np.maximum(dz[...,None],.01)
    h,w=z.shape[-2:]
    ix=np.rint(uv).astype(int)
    x,y=ix[...,0],ix[...,1]
    a=(x>=0)&(x<w)&(y>=0)&(y<h)&(dz>.10)
    obs=z[np.arange(len(z))[:,None,None],y.clip(0,h-1),x.clip(0,w-1)]/5000.
    good=a&(obs>0)&(abs(obs-dz)<=.03)
    unique=np.ones_like(a[...,0])
    for l,r in ((0,1),(1,2),(0,2)):
        unique&=(x[...,l]!=x[...,r])|(y[...,l]!=y[...,r])
    return good.all(-1)&unique,uv,obs


def geometry(mask,uv,obs,r):
    a=uv[:,:,0]-uv[:,:,1]
    b=uv[:,:,2]-uv[:,:,1]
    gap=np.minimum(obs[:,:,0],obs[:,:,2])-obs[:,:,1]
    radius=np.maximum(abs(a),abs(b)).max(-1)
    cos=(a*b).sum(-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1.e-9)
    on_x=(a[:,:,0]*b[:,:,0])<0.
    on_y=(a[:,:,1]*b[:,:,1])<0.
    across=(cos<0)
    nearest=np.where(mask,radius,np.inf).min(0)
    return dict(support=mask.any(0),both=(mask&(gap>.10)).any(0),
        opposite=(mask&across).any(0),flanked=(mask&across&(gap>.10)).any(0),
        x_or_y=(mask&(on_x|on_y)).any(0),close=(mask&(radius<=r+1)).any(0),
        local=(mask&across&(gap>.10)&(radius<=r+1)).any(0),
        near10=(nearest<=10),near30=(nearest<=30),near60=(nearest<=60),near100=(nearest<=100),
        nearest=nearest)


def process(s):
    _,z,k,poses,_=inputs(BANK/s)
    out=[]
    d=ROOT/"trace"/s
    for i,q,_,ctx,sensor,obj,_ in frames(s):
        for r in TOTAL:
            t=targets(ctx[1][r],obj)
            if not len(t.pivots):
                continue
            ix=t.pivots[t.centers,None]+t.steps[:,None]*np.arange(-1,2)
            y,x=np.divmod(ix,q.depth.shape[1])
            points=np.stack([x,y,np.ones_like(x)],-1)
            mask,uv,obs=project(points,t.reference,q.K,q.pose,k,poses,z)
            allrows=geometry(mask,uv,obs,r)
            subset=np.flatnonzero(allrows["support"])
            if not len(subset):
                assert not (d/f"{i}_{r}.npz").exists()
                continue
            idx=subset[np.unique(t.centers[subset],return_index=True)[1]]
            with np.load(d/f"{i}_{r}.npz")as a:
                assert np.array_equal(a["ix"],ix[idx]) and np.array_equal(a["ref"],t.reference[idx])
            n=len(idx)
            twice=np.flatnonzero(mask.sum(0)>=2)
            base=dict(scene=s,view=i,radius=r,n=n,multiple_directions=len(subset),
                two_any=len(np.unique(t.centers[twice])))
            base.update({a:int(v[idx].sum()) for a,v in allrows.items() if a!="nearest"})
            for key in ("opposite","close","flanked","local"):
                base["any_"+key]=len(np.unique(t.centers[allrows[key]]))
            nearest=allrows["nearest"][idx]
            base.update(nearest_sum=nearest.sum(),nearest_min=nearest.min(),nearest_median=np.median(nearest))
            have=sensor is not None
            values=sensor.ravel()[ix[idx]] if have else np.zeros((n,3))
            ref=t.reference[idx]
            close=(abs(values-ref)<=.1)&(values>0)
            side=np.array([0,2])
            bad=(values==0)
            base.update(available=n if have else 0,
                 complete=int((~bad.any(1)).sum()),miss=int(bad.any(1).sum()) if have else 0,
                 center=int(close[:,1].sum()),flanks=int(close[:,side].all(1).sum()),
                 depth=int(close.all(1).sum()),correct=int(test(values,ref)[1].sum()),
                 center_behind=int((values[:,1]>ref[:,1]+.10).sum()),
                 side_blocked=int(((values[:,side]>0)&(values[:,side]<ref[:,side]-.1)).any(1).sum()))
            # Reproject the fixed directions at alternate trajectory scales, never rerank.
            def sim(scale):
                w=poses.copy()
                v=q.pose.copy()
                w[:,:3,3]*=scale/.256
                v[:3,3]*=scale/.256
                return geometry(*project(points[idx],ref,q.K,v,k,w,z),r)
            for code,scale in (("quarter",.25),("unit",1.),("half",.128)):
                flags=sim(scale)
                for a in ("support","opposite","local"):
                    base[code+"_"+a]=int(flags[a].sum())
            out.append(base)
    save("parallax_"+s,out)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        process(sys.argv[1])
    else:
        run("parallax",{s:(set(),"v7_parallax",[s],["results/parallax_"+s+".csv"])for s in SCENES},4)
        rows=[q for s in SCENES for q in read(ROOT/"results"/("parallax_"+s+".csv"))]
        for r,n in TOTAL.items():
            assert sum(int(q["support"])for q in rows if int(q["radius"])==r)==n
        save("parallax",rows)
