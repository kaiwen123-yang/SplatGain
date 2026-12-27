"""Apply sensor-only narrow supports to actual delivered analytic and learned TUM fields.

The original model and clock files are immutable. The patch encodes every
index, orientation, peak and scale needed by the fixed readout.
"""
from dataclasses import replace
from hashlib import sha256
import sys
import cv2
import numpy as np

from experiments.v3bf_limits import stored,cluster,OUT,digest,read,publish
from experiments.v3bf_scan import PUBLIC,RUN,TRACKS,samples,unpack
from splatgain.v3bf_offsets import sheet
from splatgain.v3be_surface import Model,choose,replacement

PARENTS=("compact","au4")
ARM=("prior","reserve_only","clear_only","add","weak","round","pixel","physical","extra")
ROOT=RUN/"actual_sheets"


def source(mode,s,key):
    if (mode,s) not in PUBLIC or key not in PARENTS:
        raise ValueError("unregistered source")
    root=RUN/"inference/clock/paired"/mode/"r0"/s/key
    row,=[r for r in read(RUN/f"results/v3aw/paired/{mode}_scores.csv")
          if r["scene"]==s and r["arm"]==key and r["rep"]=="0"]
    p=root/"field.sg16"
    assert row["map_id"]==digest(p)
    path=TRACKS[mode]/"external"/s/"mav0"
    poses,images=samples(path)
    assert row["camera"]==digest(path/"gt_trajectory.csv") and len(poses)==int(row["writes"])
    prior=stored(mode,s,2)
    if key=="au4":
        values=root/"return/poses.f32"
        r,=[r for r in read(RUN/f"results/v3aw/paired/{mode}_details.csv")
          if r["scene"]==s and r["arm"]==key and r["rep"]=="0"]
        assert r["pose_sha"]==digest(values)
        updated=np.fromfile(values,dtype="<f4").astype("d").reshape(-1,4,4)
        delta={int(name[:6]):b@np.linalg.inv(a) for name,a,b in zip(images,poses,updated,strict=True)}
        moved=[]
        for q in prior:
            H=delta[int(q.frame)]
            R,t=H[:3,:3],H[:3,3]
            moved.append(replace(q,origin=R@q.origin+t,center=R@q.center+t,along=R@q.along,
                                 samples=q.samples@R.T+t,rays=q.rays@R.T))
        prior=moved
    return unpack(p.read_bytes()),row,prior,root


def minimum(q,cap):
    for n in range(10,cap+1,10):
        layout=choose(q.width,q.span,q.pitch,n)
        if layout is not None:
            return n,layout
    return None,None


def allocate(g,groups):
    locations=[]
    sheets=[]
    used=np.zeros(len(g),bool)
    for group in groups:
        reason,q,fit=sheet(group)
        if reason!="accept":
            continue
        x,y,h=abs(q.local(g[:,:3])).T
        attached=(x<q.width*.5+.65*q.pitch)&(y<q.span*.5+q.pitch)&(h<1.5*q.pitch)&~used&(g[:,10]>0.)
        idx=np.flatnonzero(attached)
        if not len(idx):
            continue
        n,layout=minimum(q,int(len(g)*.01))
        if n is None:
            continue
        locations.append(idx)
        used[idx]=True
        sheets.append((q,n,layout))
    order=np.flatnonzero(~used)
    reserved=order[np.argsort(g[order,10],kind="stable")]
    selected=[]
    start=0
    for nearby,(s,n,layout) in zip(locations,sheets,strict=True):
        more=max(0,n-len(nearby))
        older=nearby[:n]
        pick=reserved[start:start+more]
        if len(pick)!=more:
            raise ValueError("insufficient candidate slots")
        start+=more
        model=Model(s,np.r_[older,pick],layout)
        selected.append((model,nearby,pick))
    return selected


def faces(model):
    # Only the foreground support and a 35 mm margin. No test depth labels.
    p=model.sheet
    u=(p.width*.5+.035)*p.basis[:,0]
    v=(p.span*.5+.035)*p.basis[:,1]
    return p.center+np.stack([-u-v,u-v,u+v,-u+v])


def apply(g,edited,arm):
    out=g.copy()
    extra=[]
    for model,current,recycling in edited:
        if arm=="prior":
            continue
        if arm in ("extra","add"):
            if arm=="extra":
                out[current,10]=0.
            extra.append(replacement(model,"physical"))
            continue
        if arm=="reserve_only":
            out[recycling,10]=0.
            continue
        out[current,10]=0.
        if arm!="clear_only":
            cells=replacement(model,arm)
            assert len(cells)==len(model.indices)
            out[model.indices]=cells
    result=np.vstack([out,*extra])
    assert result.dtype==np.float32
    return result


def save(folder,initial,g,a):
    n=len(initial)
    ids=np.flatnonzero((g[:n]!=initial).any(1))
    indices=np.r_[ids,np.arange(n,len(g))].astype("i4")
    path=folder/(a+".npz")
    if len(indices):
        with path.open("wb") as f:
            np.savez(f,indices=indices,values=g[indices],size=len(g))
        return digest(path),len(indices),path.stat().st_size
    return "",0,0


def load(folder,r):
    g=unpack((folder/"source.sg16").read_bytes())
    if r["patch"]:
        p=folder/(r["arm"]+".npz")
        assert digest(p)==r["patch"]
        with np.load(p,allow_pickle=False) as f:
            ids=f["indices"]
            n=int(f["size"])
            assert int(r["changed"])==len(ids)==len(set(ids.tolist()))
            assert ids.min()>=0 and ids.max()<n and n>=len(g)
            out=np.zeros((n,14),"f")
            out[:len(g)]=g
            out[ids]=f["values"]
            g=out
    assert np.all(g[:,7:10]>0.) and sha256(g.tobytes()).hexdigest()==r["field"]
    return g


def write(mode,s,k):
    g,source_row,items,p=source(mode,s,k)
    d=ROOT/mode/s/k
    d.mkdir(parents=True,exist_ok=True)
    target=d/"source.sg16"
    if not target.exists():
        target.symlink_to((p/"field.sg16").resolve(strict=True))
    assert digest(target)==source_row["map_id"]
    groups=cluster(items)
    adjustments=allocate(g,groups)
    panels=np.asarray([faces(m) for m,_,_ in adjustments])
    np.save(d/"rectangles.npy",panels,allow_pickle=False)
    records=[]
    count=sum(len(m.indices) for m,_,_ in adjustments)
    references=sum(len(y) for _,y,_ in adjustments)
    recycle=sum(len(q) for _,_,q in adjustments)
    silent=sum(int((g[q,10]==0.).sum()) for _,_,q in adjustments)
    common=dict(mode=mode,scene=s,system=k,parent=source_row["map_id"],groups=len(groups),
         sheets=len(adjustments),initial=len(g),width_slots=count,nearby=references,
         used_reserve=recycle,inactive_slots=silent,base_bytes=target.stat().st_size,
         rectangle_hash=digest(d/"rectangles.npy"),clock=source_row["track"])
    for arm in ARM:
        out=apply(g,adjustments,arm)
        h,changed,nbytes=save(d,g,out,arm)
        rec=dict(**common,arm=arm,points=len(out),active=int((out[:,10]>0.).sum()),
               field=sha256(out.tobytes()).hexdigest(),patch=h,changed=changed,patch_bytes=nbytes)
        assert np.array_equal(load(d,rec),out)
        records.append(rec)
    publish(d,"maps",records)
    print(mode,s,k,len(items),len(groups),len(adjustments),references,count,recycle,silent,flush=True)


def gather():
    records=[]
    for m,s in PUBLIC:
        for k in PARENTS:
            d=ROOT/m/s/k
            rows=read(d/"maps.csv")
            assert tuple(q["arm"] for q in rows)==ARM
            assert digest(d/"rectangles.npy")==rows[0]["rectangle_hash"]
            for r in rows:
                assert (r["mode"],r["scene"],r["system"])==(m,s,k)
                assert r["parent"]==digest(d/"source.sg16")
                load(d,r)
            records+=rows
    publish(OUT,"edits",records)
    print("sealed",len(records),sum(int(a["changed"])>0 for a in records),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    assert __debug__
    if sys.argv[1]=="panel":
        gather()
    else:
        for k in PARENTS:
            write(sys.argv[1],sys.argv[2],k)
