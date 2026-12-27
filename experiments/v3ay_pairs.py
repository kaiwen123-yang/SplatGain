"""Clock-limited camera fits on the identical feature pairs as v3ar; with a profiled common error."""
import sys
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import sg_profile_pairs as lib
from experiments.v3ar_graph import ROOT as CACHE,cutoff,END,known_clock,read,publish,digest
from experiments.v3ar_dense import DENSITY
from experiments.v3ay_sensor import ROOT,OUT
from splatgain.v3ay_profile import Evidence,fit,factor_matrices,reweight,eliminate,odometry
from splatgain.v3.trajectory import evaluate

VARIANTS={"isotropic":(False,0.,.1),"axial":(True,0.,.1),"shared":(True,.004,.1),
          "soft":(True,.004,.01),"firm":(True,.004,1.),"broad":(True,.01,.1)}
FITS=(*VARIANTS,"long")
POSES=ROOT/"profile"
REFERENCE=CACHE.parent/"results/v3ar"


def links(key,full=False):
    sparse=CACHE/"incidences.npz"
    dense=DENSITY/"factors.npz"
    assert digest(sparse)==read(CACHE/"receipt.csv")[0]["data"]
    assert digest(dense)==read(DENSITY/"extra.csv")[0]["data"]
    with np.load(dense) as f:
        keep=f["ids"]<=cutoff(key)
        ids=f["ids"][keep]
        init=f["T"][keep]
    ix={i:k for k,i in enumerate(ids)}
    active,importance,lr,rr=[],[],[],[]
    for path,extra in ((sparse,False),(dense,True)):
        with np.load(path) as source:
            stamps,pairs,offsets,x,y=[source[k] for k in ("ids","edges","starts","x","y")]
        for (i,j),a,b in zip(pairs,offsets[:-1],offsets[1:],strict=True):
            if stamps[j] not in ix or (extra and not full and j-i>8):
                continue
            assert stamps[i] in ix and i<j
            active.append((ix[stamps[i]],ix[stamps[j]]))
            importance.append(1. if j-i<=8 else .65)
            lr.append(x[a:b]);rr.append(y[a:b])
    samples=Evidence(np.array(active,dtype="<i8"),np.r_[0,np.cumsum([len(q) for q in lr])].astype("<i8"),
                     np.ascontiguousarray(np.concatenate(lr),dtype="d"),np.ascontiguousarray(np.concatenate(rr),dtype="d"),
                     np.array(importance))
    control,=[r for r in read(REFERENCE/"dense_receipts.csv") if r["cut"]==str(key)
              and r["arm"]==("everything" if full else "adjacent")]
    assert len(active)==len(set(active))==int(control["pairs"])
    assert len(samples.a)==int(control["matched"]) and len(ids)==int(control["states"])
    return ids,init,samples


def build(k):
    place=POSES/str(k)
    place.mkdir(exist_ok=True,parents=True)
    rows,history=[],[]
    ids,orig,graph=links(k)
    for name in FITS:
        if name=="long":
            ids,orig,graph=links(k,True)
        spec=VARIANTS[name if name!="long" else "shared"]
        start=time.monotonic()
        updated,logs=fit(lib,orig,graph,profile=spec[0],shared=spec[1],prior=spec[2],threads=1)
        path=place/(name+".npz")
        mask=ids%8==0
        assert np.array_equal(updated[0],orig[0]) and not np.any(ids%8==4)
        np.savez(path,ids=ids[mask],poses=updated[mask])
        rows.append(dict(cut=k,name=name,states=len(orig),pairs=len(graph.ij),matches=len(graph.a),
                     writes=int(mask.sum()),depth=int(spec[0]),group_sigma=spec[1],prior=spec[2],
                     seconds=time.monotonic()-start,steps=sum(q["step"]>0 for q in logs),
                     source=digest(path),kernel=digest(Path(lib.__file__))))
        history.extend(dict(cut=k,name=name,**q) for q in logs)
        print(k,name,len(graph.ij),len(graph.a),round(rows[-1]["seconds"],3),rows[-1]["steps"],flush=True)
    publish(place,"steps",history)
    publish(place,"frozen",rows)


def poses(k,name):
    with np.load(POSES/str(k)/(name+".npz"),allow_pickle=False) as f:
        return dict(zip(f["ids"].tolist(),f["poses"],strict=True))


def seal():
    records,steps=[],[]
    for k in END:
        p=POSES/str(k)
        h=read(p/"frozen.csv")
        assert tuple(q["name"] for q in h)==FITS
        for row in h:
            assert digest(p/(row["name"]+".npz"))==row["source"] and row["kernel"]==digest(Path(lib.__file__))
        logs=read(p/"steps.csv")
        assert len(logs)==len(h)*10 and all(float(q["before"])>=float(q["after"]) for q in logs)
        records.extend(h);steps.extend(logs)
    publish(OUT,"graphs",records)
    publish(OUT,"steps",steps)


def audit():
    seal()
    common,ref=known_clock()
    rows=[]
    for k in END:
        selected=[i for i in common if i<=cutoff(k)]
        assert len(selected)==(430 if k=="full" else k)
        for name in FITS:
            T=poses(k,name)
            origin=T[selected[0]]@np.linalg.inv(ref["known"][selected[0]])
            target=origin@np.stack([ref["known"][i] for i in selected])
            estimated=np.stack([T[i] for i in selected])
            residual=np.linalg.inv(target)@estimated
            distance=np.linalg.norm(residual[:,:3,3],axis=1)
            angle=np.degrees(Rotation.from_matrix(residual[:,:3,:3]).magnitude())
            stats=evaluate(estimated,target)
            rows.append(dict(cut=k,method=name,planned=len(selected),matched=len(selected),own=len(selected),
                       anchor_cm=100.*np.sqrt(np.mean(distance**2)),tail_cm=100.*np.sqrt(np.mean(distance[-32:]**2)),
                       median_deg=np.median(angle),tail_deg=np.median(angle[-32:]),
                       ate_cm=100*stats["ate_rmse_m"],step_cm=100*stats["rpe_translation_rmse_m"],
                       step_deg=np.degrees(stats["rpe_rotation_rmse_rad"])))
    publish(OUT,"profile",rows)
    print("verified",len(rows),flush=True)


def synthetic():
    rng=np.random.default_rng(54)
    P=np.tile(np.eye(4),(5,1,1))
    P[:,0,3]=np.arange(5)*.05
    ix=np.array([[i,j] for i in range(5) for j in range(i+1,5)],dtype="<i8")
    cloud=rng.normal(0,.2,(10,40,3))+np.array([0.,0.,1.5])
    a,b=[(cloud-P[ix[:,k],None,:3,3]).reshape(-1,3) for k in (0,1)]
    support=Evidence(ix,np.arange(0,401,40,dtype="<i8"),a,b,np.ones(10))
    initial=P.copy()
    initial[1:,0,3]+=[.03,-.02,.05,-.05]
    rows=[]
    for strength in (1.e-8,1.e-5,.001,.01,.1,1.,10.):
        q,h=fit(lib,initial,support,prior=strength,threads=1,rounds=12)
        def cost(M):
            raw,counts=factor_matrices(lib,M,support,True,1)
            return reweight(eliminate(raw,.004),counts,h[-1]["radius"])[1]+odometry(M,initial,strength)[:,12,12].sum()
        dist=np.linalg.norm(q[:,:3,3]-P[:,:3,3],axis=1)
        rows.append(dict(weight=strength,frobenius=np.linalg.norm(q-P),max_position_mm=1000*dist.max(),
                         rmse_mm=1000*np.sqrt(np.mean(dist**2)),objective=cost(q),truth_cost=cost(P),initial_cost=cost(initial)))
    assert all(r["objective"]<r["initial_cost"] for r in rows)
    publish(OUT,"bias",rows)


if __name__=="__main__":
    assert __debug__
    x=sys.argv[1]
    if x in ("audit","synthetic"):
        {"audit":audit,"synthetic":synthetic}[x]()
    else:
        k=x if x=="full" else int(x)
        assert k in END
        build(k)
