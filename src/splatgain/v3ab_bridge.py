"""Depth-checked sparse reattachment, with no access to a reference trajectory."""
from functools import cached_property
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Visible:
    gray: np.ndarray
    depth: np.ndarray
    K: np.ndarray

    @cached_property
    def mask(self):
        valid = (self.depth>.30)&(self.depth<8.)
        return (valid.astype("u1")*255)

    @cached_property
    def corners(self):
        p = cv2.goodFeaturesToTrack(self.gray,maxCorners=950,qualityLevel=.004,minDistance=6.,mask=self.mask,blockSize=5)
        return p if p is not None else np.empty((0,1,2),"f")

    @cached_property
    def sparse(self):
        kp,d = cv2.SIFT_create(nfeatures=1400,contrastThreshold=.012).detectAndCompute(self.gray,None)
        if d is None:
            return np.empty((0,2),"f"),np.empty((0,128),"f")
        x = np.array([p.pt for p in kp],"f")
        descriptors = np.sqrt(d/d.sum(1,keepdims=True).clip(1.e-6))
        return x,descriptors

    @cached_property
    def thumb(self):
        h = cv2.resize(self.gray,(32,24),interpolation=cv2.INTER_AREA).astype(float).ravel()
        return (h-h.mean())/max(np.linalg.norm(h-h.mean()),1.e-8)


def track(a,b):
    x = a.corners
    if len(x)<16:
        return None
    def follow(g,h,pts):
        return cv2.calcOpticalFlowPyrLK(g,h,pts,None,winSize=(25,25),maxLevel=4,
                              criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.02))
    y,found,_ = follow(a.gray,b.gray,x)
    if y is None or found is None or not found.any():
        return None
    x,y = x[found[:,0]>0],y[found[:,0]>0]
    q,accepted,_ = follow(b.gray,a.gray,y)
    if q is None or accepted is None:
        return None
    mask = (accepted[:,0]>0)&(np.linalg.norm((q-x)[:,0],axis=1)<.85)
    return x[mask,0].copy(),y[mask,0].copy()


def match(a,b):
    x,u = a.sparse
    y,v = b.sparse
    if min(len(u),len(v))<16:
        return None
    def closest(A,B):
        best = cv2.BFMatcher(cv2.NORM_L2).knnMatch(A,B,k=2)
        return {p.queryIdx:p.trainIdx for p,q in best if p.distance<.82*q.distance}
    left,right = closest(u,v),closest(v,u)
    good = [(i,j) for i,j in left.items() if right.get(j)==i]
    if len(good)<16:
        return None
    i,j = np.array(good).T
    return x[i],y[j]


def metric_pnp(a,b,pairs):
    """Fit X_b = R X_a + t. Insufficient geometry, concentration or depth support rejects a link."""
    if pairs is None:
        return None
    x,y = (np.asarray(q,dtype="f8") for q in pairs)
    if len(x)<16:
        return None
    h,w = a.gray.shape
    inside = (x[:,0]>1)&(x[:,1]>1)&(x[:,0]<w-2)&(x[:,1]<h-2)
    inside &= (y[:,0]>1)&(y[:,1]>1)&(y[:,0]<w-2)&(y[:,1]<h-2)
    x,y = x[inside],y[inside]
    i,j = np.rint(x).astype(int).T
    z = a.depth[j,i]
    valid = (z>.30)&(z<8.)
    x,y,z = x[valid],y[valid],z[valid]
    if len(x)<16:
        return None
    xyz = np.c_[x,np.ones(len(x))]@np.linalg.inv(a.K).T*z[:,None]
    status,r,t,ids = cv2.solvePnPRansac(xyz,y,b.K,None,iterationsCount=120,reprojectionError=2.2,
                                    confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not status or ids is None or len(ids)<14 or len(ids)<.28*len(x):
        return None
    sub = ids[:,0]
    if np.linalg.eigvalsh(np.cov(x[sub].T))[0]<64.:
        return None
    r,t = cv2.solvePnPRefineLM(xyz[sub],y[sub],b.K,None,r,t)
    M = np.eye(4)
    M[:3,:3] = cv2.Rodrigues(r)[0]
    M[:3,3] = t.ravel()
    if not np.isfinite(M).all() or np.linalg.norm(M[:3,3])>2.5:
        return None
    p = xyz@M[:3,:3].T+M[:3,3]
    uv = p[:,:2]/p[:,2:].clip(.1)*b.K.diagonal()[:2]+b.K[:2,2]
    err = np.linalg.norm(uv-y,axis=-1)
    good = (err<=2.20)&(p[:,2]>.15)
    if good.sum()<14 or np.median(err[good])>1.3:
        return None
    cells = (y[good,0]*4/w).astype(int)+4*(y[good,1]*3/h).astype(int)
    if len(np.unique(cells))<4:
        return None
    i,j = np.rint(y).astype(int).T
    depth = b.depth[j,i]
    check = good&(depth>.30)&(depth<8.)
    consistent = check&(abs(p[:,2]-depth)<.025+.008*p[:,2]**2)
    if consistent.sum()<8 or consistent.sum()<.55*check.sum():
        return None
    return M,dict(inliers=int(good.sum()),count=int(len(x)),cells=len(np.unique(cells)),
                  supported=int(consistent.sum()),geometric=int(check.sum()),median_px=float(np.median(err[good])))


def link(a,b,method):
    if method not in ("flow","sift"):
        raise ValueError("unknown sparse method")
    return metric_pnp(a,b,track(a,b) if method=="flow" else match(a,b))
