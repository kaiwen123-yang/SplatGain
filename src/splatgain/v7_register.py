"""Independent photometric pose witness from a compact map and raw RGB-D."""
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .v7_observe import render


def match(im,z,draw,k):
    """Map a 3D raw measurement to the current render. Does not sample render depth as truth."""
    cv2.setRNGSeed(7153)
    h,w=z.shape
    a=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    b=cv2.cvtColor(draw,cv2.COLOR_RGB2GRAY)
    K=np.array([[k[0],0,k[2]],[0,k[1],k[3]],[0.,0.,1.]],dtype="d")
    mask=cv2.erode(((z>=1500)&(z<=40000)).astype("u1"),np.ones((3,3),"u1"))
    points=cv2.goodFeaturesToTrack(a,540,.006,6,blockSize=5,mask=mask)
    failed=np.zeros(11)
    if points is None or len(points)<12:
        return failed
    p=points.reshape(-1,2)
    target,st,error=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(23,23),maxLevel=3)
    chk,back,_=cv2.calcOpticalFlowPyrLK(b,a,target,None,winSize=(23,23),maxLevel=3)
    x,y=p.astype(int).T
    depth=np.stack([z[y+i,x+j]for i,j in ((0,0),(0,1),(0,-1),(1,0),(-1,0))],1).astype("d")/5000.
    valid=(st[:,0]>0)&(back[:,0]>0)&(np.linalg.norm(chk-p,axis=1)<2.25)&(error[:,0]<32)
    valid&=(depth.max(1)-depth.min(1)<.06)&(x>2)&(x<w-3)&(y>2)&(y<h-3)
    if valid.sum()<12:
        return failed
    X=np.column_stack([(p[valid]-k[2:])/k[:2],np.ones(valid.sum())])*np.median(depth[valid],axis=1)[:,None]
    v=target[valid].astype("d")
    ok,r,t,subset=cv2.solvePnPRansac(X,v,K,None,iterationsCount=100,reprojectionError=3.25,confidence=.995,
                                      flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(subset)<12:
        return failed
    use=subset.flatten()
    ok,r,t=cv2.solvePnP(X[use],v[use],K,None,r,t,True,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not np.isfinite(t).all() or not np.isfinite(r).all():
        return failed
    diff=np.linalg.norm(cv2.projectPoints(X,r,t,K,None)[0].reshape(-1,2)-v,axis=1)
    before=np.linalg.norm(p[valid]-v,axis=1)
    # The same inliers are used to check rotation-only vs full residual reduction.
    angle=np.linalg.norm(r)
    if angle>.20 or np.linalg.norm(t)>.20:
        return failed
    return np.r_[t.ravel(),r.ravel(),len(use),len(use)/len(v),np.median(diff[use]),np.median(before[use]),
                  np.median(abs(diff[use]-np.median(diff[use])))]


@torch.inference_mode()
def reference(c,z,k,T,g):
    p=torch.as_tensor(g,device="cuda",dtype=torch.float)
    inv=torch.linalg.inv(p.new_tensor(T))
    K=p.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1]])
    data=[]
    for j in range(0,len(T),4):
        sl=slice(j,j+4)
        img,_,_=render(p,inv[sl],K,z.shape[1],z.shape[2])
        color=(img[...,:3]*255.).clamp(0,255).byte().cpu().numpy()
        data.extend(match(c[i+j],z[i+j],im,k) for i,im in enumerate(color))
    a=np.stack(data)
    a[0]=0.
    a[:,:3]=(T[:,:3,:3]@a[:,:3,None])[...,0]/.02
    a[:,3:6]=(T[:,:3,:3]@a[:,3:6,None])[...,0]/.01
    return a


def attenuate(a):
    dx=a[:,:6]
    count,ratio,err,before,spread=a[:,6:].T
    w=np.clip((count-12.)/35,0,1)*np.clip(ratio/.65,0,1)*np.clip((before-err-.85)/3,0,1)
    w*=np.minimum(1.,3./np.maximum(.001,np.linalg.norm(dx,axis=1)))
    return w[:,None]*dx
