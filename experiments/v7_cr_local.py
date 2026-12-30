"""Diagnostic camera replacement and temporal depth repeatability on separately tracked RGB patches."""
import sys
import hashlib
import cv2
from experiments.v7_cr_common import (init,gpu,inputs,draw,map_bytes,decode,batches,partitions,Counts,
        save,collect,certify,COR,TARGET,decompress,read,np,torch)
from experiments.v7_cr_pair import observe,track,refine
from experiments.v7_relocate import saved


def patches(a,b,prior,target,M,K):
    # Fixed grid, forward and backward LK, without using any target depth in correspondence search.
    x,y=np.meshgrid(np.arange(10,632,16),np.arange(10,470,16))
    key=np.stack([x,y],-1).reshape(-1,1,2).astype("f")
    dest,ok,_=cv2.calcOpticalFlowPyrLK(a,b,key,None,winSize=(15,15),maxLevel=3,minEigThreshold=.0005)
    rev,good,_=cv2.calcOpticalFlowPyrLK(b,a,dest,None,winSize=(15,15),maxLevel=3,minEigThreshold=.0005)
    u,v=key[:,0].astype(int).T
    s,t=dest[:,0].round().astype(int).T
    use=(ok[:,0]>0)&(good[:,0]>0)&(np.linalg.norm(rev[:,0]-key[:,0],axis=1)<.5)
    use&=(s>=4)&(s<636)&(t>=4)&(t<476)
    s,t=s.clip(4,635),t.clip(4,475)
    z=prior[v,u]
    truth=target[t,s]
    X=np.column_stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones(len(u))])*z[:,None]
    Y=X@M[:3,:3].T+M[:3,3]
    px=Y@K.T
    residual=np.linalg.norm(px[:,:2]/px[:,2:].clip(.05)-dest[:,0],axis=1)
    both=use&(z>0)&(truth>0)&(Y[:,2]>.05)
    def smooth(d,x,y):
        p,q=np.meshgrid(np.arange(-2,3),np.arange(-2,3))
        data=d[y[:,None]+p.ravel(),x[:,None]+q.ravel()]
        return (data.min(1)>0)&(np.ptp(data,axis=1)<=.10)
    flat=smooth(prior,u,v)&smooth(target,s,t)
    return np.stack([truth[both],(Y[:,2]-truth)[both],residual[both],flat[both]],1)


@torch.inference_mode()
def measure(n):
    init()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(43)
    r,*_=inputs(n)
    K=r["K"]
    g=gpu(decode(map_bytes("lap"+str(n))))
    full=saved(n)["full"]
    root=COR/"paths"/str(next(i for i in (1,2,3)if i!=n))
    hashes={int(q["id"]):q["sha"]for q in read(root/"list.csv")}
    table=[]
    count=Counts(n)
    for ix,Q,d,lost in batches(r):
        ref,_=draw(g,Q,K,lost)
        valid=r["valid"][ix,None,None]
        A=np.where(valid,r["previous"][ix],Q)
        B=np.where(valid,full[ix],Q)
        rel=np.linalg.inv(Q)@A
        prior=np.zeros((len(ix),480,640),dtype="f")
        target=d.cpu().numpy()
        for j in np.flatnonzero(valid[:,0,0]):
            i=r["order"][ix[j]]
            raw=decompress((root/"frames"/str(i-1)).read_bytes())
            assert hashlib.sha256(raw).hexdigest()==hashes[i-1]
            a=observe(raw)
            b=observe(decompress((TARGET/str(i)).read_bytes()))
            prior[j]=np.frombuffer(raw,dtype="<u2",offset=921600).reshape(480,640).astype("f")*.001
            rel[j],ok,_,_=track(a,b,prior[j],K,rel[j])
            if ok:
                table.append(patches(a,b,prior[j],target[j],rel[j],K))
        delta=refine(gpu(rel),gpu(prior),d,K).cpu().numpy()
        bands=partitions(d,lost)
        count.add("map",ref,d,ref,bands)
        for name,m in (("rgb",rel),("rgb_depth",delta)):
            X=A@np.linalg.inv(m)
            for label,Y in ((name,X),("full_"+name,B@np.linalg.inv(Q)@X)):
                pred,_=draw(g,Y,K,lost)
                count.add(label,pred,d,ref,bands)
    rows=count.rows()
    certify(n,rows)
    save("cr_local_"+str(n),rows)
    z,err,pixel,smooth=np.concatenate(table).T
    report=[]
    for name,use in (("all",z>0),("subpixel",pixel<=1.),("smooth",(pixel<=1.)&(smooth>0))):
        for part,mask in (("all",z>0),("near",z<2),("mid",(z>=2)&(z<4)),("far",z>=4)):
            a=err[use&mask]
            report.append(dict(fold=n,arm=name,band=part,frames=len(table),tracks=len(a),
                    ok2=int((abs(a)<=.02).sum()),ok10=int((abs(a)<=.10).sum()),
                    close=int((a<-.10).sum()),distant=int((a>.10).sum()),
                    median_mm=float(np.median(abs(a))*1000.),p90_mm=float(np.quantile(abs(a),.90)*1000.)))
    save("cr_patches_"+str(n),report)


if __name__=="__main__":
    if sys.argv[1:]:
        measure(int(sys.argv[1]))
    else:
        collect("cr_local","v7_cr_local",["cr_local","cr_patches"])
