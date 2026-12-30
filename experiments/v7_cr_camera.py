"""Frozen field, different cameras. Rigid registration uses only pre-frame camera updates."""
import sys
from scipy.spatial.transform import Rotation
from experiments.v7_cr_common import (inputs,init,draw,gpu,decode,map_bytes,batches,partitions,
        Counts,certify,save,collect,torch,np)
from experiments.v7_relocate import saved


def fit(X,Y):
    # Least squares on camera centres and three unit axes (one metre each).
    x,y=X[:,:3,3],Y[:,:3,3]
    u,_,vt=np.linalg.svd((y-y.mean(0)).T@(x-x.mean(0))+(Y[:,:3,:3]@X[:,:3,:3].transpose(0,2,1)).sum(0))
    H=np.eye(4)
    H[:3,:3]=u@np.diag([1.,1.,np.linalg.det(u@vt)])@vt
    H[:3,3]=y.mean(0)-H[:3,:3]@x.mean(0)
    return H


def alternatives(n,r):
    orig=saved(n)
    X=r["baseline"]
    v=r["valid"]
    assert np.allclose(orig["identity"][v],X[v])
    target=orig["full"]
    options={k:orig[k]for k in ("graph","full","shift","turn","half","double","reverse","earlier","witness")}
    options["rigid"]=fit(X[v],target[v])@X
    # Out-of-sample global and piecewise rigid correction. No target RGB-D.
    for window in (len(X),32,8):
        Y=X.copy()
        for start in range(0,len(X),window):
            ids=np.arange(start,min(start+window,len(X)))
            ids=ids[v[ids]]
            for j in range(2):
                train,test=ids[1-j::2],ids[j::2]
                if len(train):
                    Y[test]=fit(X[train],target[train])@X[test]
        options["cross_"+("rigid" if window==len(X)else str(window))]=Y
    options["previous"]=r["previous"]
    return options


def lenses(K):
    for name in ("fxfy","cx","cy"):
        for s in (1,-1):
            A=K.copy()
            if name=="fxfy":
                A[[0,1],[0,1]]*=1+s*.03
            else:
                A[int(name=="cy"),2]+=s*8
            yield name+("_plus"if s==1 else "_minus"),A
    A=K.copy()
    A[:2,2]-=.5
    yield "corner",A


@torch.inference_mode()
def analyze(n):
    init()
    r,*_=inputs(n)
    s="lap"+str(n)
    g=gpu(decode(map_bytes(s)))
    K=r["K"]
    count=Counts(n)
    variants=alternatives(n,r)
    v=r["valid"]
    X=r["baseline"][v]
    info=[]
    for name,P in variants.items():
        D=np.linalg.inv(X)@P[v]
        change=np.linalg.norm(D[:,:3,3],axis=1)*1000.
        angle=Rotation.from_matrix(D[:,:3,:3]).magnitude()*180./np.pi
        info.append(dict(fold=n,arm=name,cameras=len(X),median_mm=float(np.median(change)),
                         p90_mm=float(np.quantile(change,.90)),median_deg=float(np.median(angle)),
                         p90_deg=float(np.quantile(angle,.90))))
    for ix,Q,d,lost in batches(r):
        ref,_=draw(g,Q,K,lost)
        bands=partitions(d,lost)
        count.add("map",ref,d,ref,bands)
        for name,Y in variants.items():
            P=np.where(v[ix,None,None],Y[ix],Q)
            z,_=draw(g,P,K,lost)
            count.add(name,z,d,ref,bands)
        for name,A in lenses(K):
            z,_=draw(g,Q,A,lost)
            count.add(name,z,d,ref,bands)
        for pct in (95,98,102,105):
            count.add("scale_"+str(pct),ref*(pct/100.),d,ref,bands)
    rows=count.rows()
    certify(n,rows)
    save("cr_camera_"+str(n),rows)
    save("cr_motion_"+str(n),info)


if __name__=="__main__":
    if sys.argv[1:]:
        analyze(int(sys.argv[1]))
    else:
        collect("cr_camera","v7_cr_camera",["cr_camera","cr_motion"])
