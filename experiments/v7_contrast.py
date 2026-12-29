"""Sealed query-side RGB evidence and phase mismatch, diagnostic only."""
import os
import sys
import cv2
import numpy as np
from experiments.v7_trace import SCENES,TOTAL,frames,ROOT,test
from experiments.v7_parallax import read,run,save


def sample_indices(ix,shape,radius=5):
    y,x=np.divmod(ix,shape[1])
    y=y.astype('i')
    x=x.astype('i')
    v,u=np.mgrid[-radius:radius+1,-radius:radius+1].reshape(2,-1)
    y=y[None]+v[:,None,None]
    x=x[None]+u[:,None,None]
    ok=((y>=0)&(x>=0)&(y<shape[0])&(x<shape[1])).all(-1)
    return v,u,(y.clip(0,shape[0]-1)*shape[1]+x.clip(0,shape[1]-1)),ok


def contrast(values):
    # How different is the centre from its two flanks, correcting for a smooth colour slope?
    l,c,r=np.moveaxis(values,-2,0)
    def dist(x):
        return np.linalg.norm(x,axis=-1)/np.sqrt(3)
    return np.minimum(dist(l-c),dist(r-c))-.5*dist(l-r)


def align(image,mask,ids,dy,dx):
    # Average image edge energy on other mask boundaries, away from all tested centres.
    v=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype("f")/255
    edge=np.hypot(cv2.Sobel(v,-1,1,0),cv2.Sobel(v,-1,0,1))
    band=cv2.morphologyEx(mask.astype("u1"),cv2.MORPH_GRADIENT,np.ones((3,3),"u1"))
    avoid=np.zeros_like(band)
    avoid.ravel()[ids.ravel()]=1
    band[cv2.dilate(avoid,np.ones((23,23),"u1"))>0]=0
    band[:6]=0;band[-6:]=0;band[:,:6]=0;band[:,-6:]=0
    y,x=np.where(band)
    if len(y)<30:
        return len(y),len(dy)//2,0.
    mass=edge[dy[:,None]+y[None],dx[:,None]+x[None]].mean(1)
    j=mass.argmax()
    return len(y),int(j),float(mass[j]-mass[len(mass)//2])


def inspect(s):
    rows=[]
    for i,q,_,ctx,sensor,obj,_ in frames(s):
        for r in TOTAL:
            f=ROOT/"trace"/s/f"{i}_{r}.npz"
            if not f.exists():
                continue
            with np.load(f)as t:
                ix,ref=t["ix"],t["ref"]
            y,x,ids,ok=sample_indices(ix,q.depth.shape)
            count,j,gain=align(q.rgb,obj,ix,y,x)
            v=q.rgb.reshape(-1,3)[ids].astype('f')/255.
            color=contrast(v)
            use=(color>.04)&ok
            strong=(color>.10)&ok
            center=len(y)//2
            controls=[]
            for sign in (-1,1):
                y0,x0=np.divmod(ix,q.depth.shape[1])
                # Same direction, adjacent sample three radii past a flank on non-object pixels.
                ry=y0+sign*4*(y0[:,1]-y0[:,0])[:,None]
                rx=x0+sign*4*(x0[:,1]-x0[:,0])[:,None]
                mask=((ry>=0)&(ry<obj.shape[0])&(rx>=0)&(rx<obj.shape[1])).all(1)
                idx=(ry*obj.shape[1]+rx).clip(0,obj.size-1)
                mask&=~obj.ravel()[idx].any(1)
                dep=q.depth.ravel()[idx]
                mask&=(dep>.3).all(1)&(np.ptp(dep,axis=1)<.03)
                controls.extend(contrast(q.rgb.reshape(-1,3)[idx[mask]].astype('f')/255.).tolist())
            controls=np.asarray(controls)
            obs=sensor.ravel()[ids] if sensor is not None else np.zeros_like(ids)
            passed=np.array([test(a,ref)[1]for a in obs])&ok
            missing=(obs[center]<=0).any(1)
            with np.load(ROOT/"clearance"/s/f"{i}_{r}.npz")as flags:
                assert np.array_equal(flags["ix"],ix)
                impossible=~flags["all_both_free"]
            rows.append(dict(scene=s,view=i,radius=r,n=len(ref),other_boundary=count,
                  dx=x[j],dy=y[j],edge_gain=gain,weak=int(use[center].sum()),strong=int(strong[center].sum()),
                  weak_no_free=int((use[center]&impossible).sum()),weak_aligned=int(use[j].sum()),
                  weak_max=int(use.sum(1).max()),weak_oracle=int(use.any(0).sum()),
                  strong_aligned=int(strong[j].sum()),control_n=len(controls),control_weak=int((controls>.04).sum()),
                  control_strong=int((controls>.10).sum()),sensor=len(ref)if sensor is not None else 0,
                  raw=int(passed[center].sum()),aligned=int(passed[j].sum()),best_shift=int(passed.sum(1).max()),
                  best_point=int(passed.any(0).sum()),no_return=int(missing.sum()) if sensor is not None else 0,
                  contrast_missing=int((missing&use[center]).sum())if sensor is not None else 0))
    save("contrast_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    if sys.argv[1:]:
        inspect(sys.argv[1])
    else:
        run("contrast",{s:(set(),"v7_contrast",[s],[f"results/contrast_{s}.csv"])for s in SCENES},4)
        items=[q for s in SCENES for q in read(ROOT/"results"/("contrast_"+s+".csv"))]
        for r,n in TOTAL.items():
            assert sum(int(q["n"])for q in items if int(q["radius"])==r)==n
        save("contrast",items)
