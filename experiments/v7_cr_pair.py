"""Post-hoc motion tests on adjacent pairs only. Never feed query RGB-D back into a map."""
import sys
import cv2
import hashlib
from experiments.v7_cr_common import (inputs,init,draw,gpu,decode,map_bytes,batches,partitions,
        Counts,certify,save,collect,torch,np,COR,read,decompress,TARGET)
from experiments.v7_cr_rays import warp
from experiments.v7_alignment import local
from splatgain.v7_alignment_probe import apply,estimate


def observe(raw):
    image=np.frombuffer(raw,dtype=np.uint8,count=921600).reshape(480,640,3)
    return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)


def reprojection(K,X,U):
    Y=X@U[:3,:3].T+U[:3,3]
    px=Y@K.T
    return px[:,:2]/px[:,2:]


def track(A,B,z,K,M):
    key=cv2.goodFeaturesToTrack(A,1200,.003,6,mask=(z>0).astype("u1"),blockSize=5)
    if key is None or len(key)<30:
        return M,False,[],[]
    f,a,_=cv2.calcOpticalFlowPyrLK(A,B,key,None,winSize=(21,21),maxLevel=3)
    back,b,_=cv2.calcOpticalFlowPyrLK(B,A,f,None,winSize=(21,21),maxLevel=3)
    u,v=key[:,0].T
    good=(a[:,0]>0)&(b[:,0]>0)&(np.linalg.norm(back[:,0]-key[:,0],axis=1)<.75)
    d=z[v.round().astype(int),u.round().astype(int)]
    X=np.column_stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)])*d[:,None]
    Y=f[:,0].astype("d")
    idx=np.flatnonzero(good&(d>.3)&(d<8.))
    train,test=idx[::2],idx[1::2]
    if min(len(train),len(test))<15:
        return M,False,[],[]
    ok,r,t,inliers=cv2.solvePnPRansac(X[train],Y[train],K,None,iterationsCount=160,
                         reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(inliers)<12:
        return M,False,[],[]
    ii=train[inliers[:,0]]
    r,t=cv2.solvePnPRefineLM(X[ii],Y[ii],K,None,r,t)
    S=np.eye(4)
    S[:3,:3]=cv2.Rodrigues(r)[0]
    S[:3,3]=t.ravel()
    if not np.isfinite(S).all()or np.linalg.norm(S[:3,3])>.4 or np.linalg.norm(r)>.30:
        return M,False,[],[]
    def error(U):
        return np.linalg.norm(reprojection(K,X[test],U)-Y[test],axis=1)
    return S,True,error(M),error(S)


def refine(M,z,d,K):
    # Only the diagnostic fit samples query depths. Reported depth uses the full view and is in-sample.
    pixels=torch.arange(480*640,device=d.device).reshape(480,640)
    idx=pixels[3::6,3::6].flatten()
    xyz=local(z,gpu(K)[None].expand(len(z),-1,-1),idx)
    ok=xyz[...,2]>0
    cams=torch.eye(4,device=d.device)[None].expand(len(d),4,4)
    m=torch.arange(len(z),device=d.device)[:,None]
    step=estimate(M,xyz,ok,cams,K.ravel()[[0,4,2,5]],d.float(),m)
    return apply(M,step)


@torch.inference_mode()
def analyze(n):
    init()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(43)
    r,*_=inputs(n)
    K=r["K"]
    g=gpu(decode(map_bytes("lap"+str(n))))
    root=COR/"paths"/str(next(i for i in (1,2,3)if i!=n))
    hashes={int(t["id"]):t["sha"]for t in read(root/"list.csv")}
    errors=[[],[]]
    count=Counts(n)
    tested=0
    for ix,Q,d,lost in batches(r):
        ref,_=draw(g,Q,K,lost)
        allowed=r["valid"][ix]
        rel=np.linalg.inv(Q)@np.where(allowed[:,None,None],r["previous"][ix],Q)
        poses=rel.copy()
        prior=np.zeros((len(ix),480,640),dtype="f")
        accepted=np.zeros(len(ix),bool)
        for j in np.flatnonzero(allowed):
            i=r["order"][ix[j]]
            a=decompress((root/"frames"/str(i-1)).read_bytes())
            assert hashlib.sha256(a).hexdigest()==hashes[i-1] and (i-1)%8==3
            b=decompress((TARGET/str(i)).read_bytes())
            prior[j]=np.frombuffer(a,dtype="<u2",offset=921600).reshape(480,640).astype("f")*.001
            poses[j],accepted[j],before,after=track(observe(a),observe(b),prior[j],K,rel[j])
            if accepted[j]:
                errors[0].extend(before)
                errors[1].extend(after)
        tested+=int(accepted.sum())
        z=gpu(prior)
        A,B=gpu(rel),gpu(poses)
        bands=partitions(d,lost)
        bands["pnp"]=(d>0)&gpu(accepted,torch.bool)[:,None,None]
        bands["no_pnp"]=(d>0)&~gpu(accepted,torch.bool)[:,None,None]
        count.add("map",ref,d,ref,bands)
        for name,T in (("warp_one",A),("pnp",B),("depth_fit",refine(A,z,d,K)),("both_fit",refine(B,z,d,K))):
            pred=warp(z,T.cpu().numpy(),K)
            count.add(name,pred,d,ref,bands)
    rows=count.rows()
    certify(n,rows)
    save("cr_pair_"+str(n),rows)
    report=[]
    for arm,error in zip(("original","pnp"),errors,strict=True):
        assert np.isfinite(error).all()and tested>0
        report.append(dict(fold=n,arm=arm,valid=int(r["valid"].sum()),fitted=tested,
                      held_tracks=len(error),median_px=float(np.median(error)),p90_px=float(np.quantile(error,.90)),
                      within2=int((np.array(error)<=2).sum())))
    save("cr_flow_"+str(n),report)


if __name__=="__main__":
    if sys.argv[1:]:
        analyze(int(sys.argv[1]))
    else:
        collect("cr_pair","v7_cr_pair",["cr_pair","cr_flow"])
