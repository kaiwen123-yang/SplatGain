"""Dense RGB-D pair registration with reliability checks on held sensor pixels.

The input poses are predicted increments between consecutive non-query
measurements. A missing frame is never replaced by a query or a reference pose.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Level:
    K: np.ndarray
    grey: np.ndarray
    depth: np.ndarray
    xyz: np.ndarray
    normal: np.ndarray
    grad: np.ndarray
    valid: np.ndarray
    cells: np.ndarray
    tests: np.ndarray


def make_level(grey, depth, K, stride):
    # Central tangents require a smooth valid cross.
    h,w = depth.shape
    v,u = np.indices((h,w))
    x = np.stack([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(v)],-1)
    p = x * depth[...,None]
    normal = np.cross(p[:,2:]-p[:,:-2],(np.roll(p,-1,0)-np.roll(p,1,0))[:,1:-1])
    norm = np.linalg.norm(normal,axis=-1)
    n = np.zeros_like(p)
    n[:,1:-1] = normal/np.maximum(norm[...,None],1.e-9)
    dz = cv2.dilate(depth,None)-cv2.erode(depth,None)
    valid = ((depth>=.30)&(depth<=8.)&(dz<.05+.02*depth)&((n*x).sum(-1)>.15)
             &(v>1)&(v<h-2)&(u>1)&(u<w-2))
    g = cv2.GaussianBlur(grey,(3,3),.8)
    grad = np.stack([cv2.Sobel(g,cv2.CV_32F,1,0,scale=.125),
                     cv2.Sobel(g,cv2.CV_32F,0,1,scale=.125)],-1)
    sample = ((v%stride)==((u//stride*13+3)%stride))&((u%stride)==(v//stride*7+1)%stride)
    review = ((u//stride+3*(v//stride))%7)==0
    return Level(K,g,depth,p,n,grad,valid,np.where(valid&sample&~review),np.where(valid&sample&review))


def pyramid(rgb, z, K):
    grey = cv2.cvtColor(rgb.astype("f"),cv2.COLOR_RGB2GRAY)
    out = []
    for scale,step in ((4,3),(2,6)):
        k = K.copy()
        shift = (scale-1)*.5
        k[:2,2] -= shift
        k[:2] /= scale
        # Keep the calibrated depth ray for this decimation phase.
        depth = z[scale//2::scale,scale//2::scale].astype("f")
        kd = k.copy()
        kd[:2,2] -= .5/scale
        # RGB and depth must correspond to the same selected pixel centre.
        image = cv2.GaussianBlur(grey,(5,5),scale*.45)[scale//2::scale,scale//2::scale]
        out.append(make_level(image,depth,kd,step))
    return out


def left_increment(step):
    T = np.eye(4)
    T[:3,:3] = Rotation.from_rotvec(step[3:]).as_matrix()
    T[:3,3] = step[:3]
    return T


def stats(a,b,T,review=False):
    sites = a.tests if review else a.cells
    src = a.xyz[sites]
    if len(src)<32:
        return None
    p = src@T[:3,:3].T + T[:3,3]
    uv = p[:,:2]/p[:,2:].clip(.1)*b.K.diagonal()[:2]+b.K[:2,2]
    x,y = np.rint(uv).astype(int).T
    h,w = b.depth.shape
    i = np.flatnonzero((x>=2)&(x<w-2)&(y>=2)&(y<h-2)&(p[:,2]>.2))
    d = b.depth[y[i],x[i]]
    use = b.valid[y[i],x[i]]&(abs(d-p[i,2])<.09+.015*p[i,2])
    i = i[use]
    if len(i)<32:
        return None
    p = p[i]
    target = (y[i],x[i])
    n = b.normal[target]
    xyz = b.xyz[target]
    source_n = a.normal[sites][i]@T[:3,:3].T
    match = np.abs((source_n*n).sum(1)).clip(0.,1.)
    ok = match>.55
    conf = ok*match**2
    z = p[:,2]
    scale = .010+.003*z*z
    projected = np.einsum("nd,nd->n",xyz-p,n)
    sample = uv[i].astype("f").reshape(-1,1,2)
    img = cv2.remap(b.grey,sample,None,cv2.INTER_LINEAR).ravel()
    residual = a.grey[sites][i]-img
    # A robust exposure offset is shared by the current pair only.
    residual -= np.median(residual)
    weight = conf/(1.+(projected/scale)**2)
    if review:
        hits = ok&(abs(projected)<2.5*scale)&(abs(residual)<.12)
        cost = np.minimum(abs(projected)/scale,3.)+.4*np.minimum(abs(residual)/.045,3.)
        return dict(count=len(i),overlap=float(hits.sum()/len(src)),score=float(np.mean(cost)),
                    plane=float(np.median(abs(projected))),color=float(np.median(abs(residual))))
    grad = cv2.remap(b.grad,sample,None,cv2.INTER_LINEAR).reshape(-1,2)
    grad *= b.K.diagonal()[:2]/z[:,None]
    intensity = np.c_[grad,-np.sum(grad*p[:,:2],axis=1)/z]
    w_photo = .65*weight/(1.+(residual/.035)**2)
    u = np.c_[n,np.cross(p,n)]
    v = np.c_[intensity,np.cross(p,intensity)]
    A = u.T*(weight/scale**2)
    B = v.T*(w_photo/.035**2)
    H = A@u+B@v
    g = A@projected+B@residual
    return H,g,float(weight.sum()),len(i)


def align(a,b,start):
    T = start.copy()
    steps = 0
    weakest = 1.
    for level,limit in enumerate((5,5)):
        for k in range(limit):
            data = stats(a[level],b[level],T)
            if data is None:
                return None,dict(status="insufficient",steps=steps)
            H,g,total,num = data
            if total<35:
                return None,dict(status="weak",steps=steps)
            D = np.diag([1.,1.,1.,.5,.5,.5])
            eig = np.linalg.eigvalsh(D@H@D)
            relative = max(0.,eig[0]/max(eig[-1],1.))
            weakest = min(weakest,relative)
            # Keep the camera increment bounded along poorly observed axes.
            damping = max(10.,1.e-5*eig[-1])
            step = D@np.linalg.solve(D@H@D+np.eye(6)*damping,D@g)
            step /= max(1.,np.linalg.norm(step[:3])/.045,np.linalg.norm(step[3:])/.035)
            T = left_increment(step)@T
            steps += 1
            if np.linalg.norm(step)<3.e-5:
                break
    after = stats(a[-1],b[-1],T,True)
    if after is None:
        return None,dict(status="rejected",steps=steps)
    before = stats(a[-1],b[-1],start,True)
    ok = (after["overlap"]>.23 and after["plane"]<.035 and after["color"]<.09 and
          np.linalg.norm(T[:3,3])<.25 and Rotation.from_matrix(T[:3,:3]).magnitude()<.2 and
          (before is None or after["score"]<=before["score"]+.15))
    return (T if ok else None),dict(**after,status="accepted" if ok else "rejected",
                                   min_ratio=weakest,steps=steps)
