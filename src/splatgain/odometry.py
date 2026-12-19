"""Short-range RGB-D odometry. No supplied poses, query images or map dependencies."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Observation:
    time: float
    K: np.ndarray
    gray: np.ndarray
    z: np.ndarray

    @classmethod
    def from_rgbd(cls, time, K, rgb, z):
        if rgb.shape != (*z.shape, 3) or K.shape != (3, 3) or not np.isfinite(time):
            raise ValueError("expected registered RGB-D and pinhole calibration")
        if not np.isfinite(K).all() or min(K[0,0], K[1,1]) <= 0 or K[0,1] != 0:
            raise ValueError("invalid or skewed calibration")
        gray = cv2.cvtColor(np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        depth = np.where(np.isfinite(z) & (z>=.12) & (z<=8.), z, 0.)
        return cls(time, K, gray, depth)


def xyz(uv, z, K):
    return np.column_stack(((uv-K[:2,2])/K.diagonal()[:2], np.ones(len(z))))*z[:, None]


def project(p, K):
    return p[:, :2]*K.diagonal()[:2]/p[:, 2:] + K[:2, 2]


def motion(t, r):
    out = np.eye(4)
    out[:3, :3] = cv2.Rodrigues(np.asarray(r, float).reshape(3))[0]
    out[:3, 3] = np.asarray(t).reshape(3)
    return out


def transform(p, T):
    return p @ T[:3, :3].T + T[:3, 3]


def refine_depth(a, b, initial, points, uv):
    """Reassociate each iteration. Tie the depth update to the sparse inlier rays."""
    h, w = b.z.shape
    T = initial.copy()
    y, x = np.mgrid[3:a.z.shape[0]-3:6, 3:a.z.shape[1]-3:6]
    keep = a.z[y, x]>0
    source = xyz(np.column_stack((x[keep], y[keep])), a.z[y[keep],x[keep]], a.K)
    used = 0
    for distance in (.09,.06,.04,.03):
        p = transform(source, T)
        p = p[p[:, 2]>.12]
        i, j = np.rint(project(p, b.K)).astype(int).T
        good = (i>1) & (j>1) & (i<w-2) & (j<h-2)
        i,j,p = i[good],j[good],p[good]
        u = i[:, None]+[0,-2,2,0,0]
        v = j[:, None]+[0,0,0,-2,2]
        z = b.z[v,u]
        valid = (z.min(1)>0) & (np.ptp(z,axis=1)<.07) & (np.abs(z[:,0]-p[:,2])<distance)
        if valid.sum()<100:
            break
        p = p[valid]
        samples = np.stack((u[valid],v[valid]), -1).reshape(-1, 2)
        center,left,right,up,down = xyz(samples, z[valid].ravel(), b.K).reshape(-1,5,3).transpose(1,0,2)
        n = np.cross(right-left,down-up)
        n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-10)
        err = np.sum((p-center)*n,axis=1)
        jac = np.column_stack((n,np.cross(p,n)))
        weight = 1./(1+(err/.015)**2)
        # Normal equations for reprojection in pixels and local point-to-plane in m.
        sp = transform(points,T)
        residual = (project(sp,b.K)-uv).ravel()
        sj = np.zeros((len(sp),2,3))
        sj[:,0,0] = b.K[0,0]/sp[:,2]
        sj[:,1,1] = b.K[1,1]/sp[:,2]
        sj[:,:,2] = -sp[:,:2]*b.K.diagonal()[:2]/sp[:,2:]**2
        joint = np.concatenate((sj,np.cross(sp[:,None,:],sj)),2).reshape(-1,6)
        scale = len(points)/len(p)/.015**2
        normal = joint.T@joint + scale*((jac.T*weight)@jac)
        rhs = joint.T@residual + scale*(jac.T@(weight*err))
        step = np.linalg.solve(normal+np.eye(6)*1.e-6,-rhs)
        T = motion(step[:3],step[3:])@T
        used = len(p)
    return T, used


def register(a, b, refine=True, *, more_features=False, reverse=False, epipolar=False):
    """Return T_current_from_previous even for a current-depth reverse fit."""
    if not a.time < b.time:
        raise ValueError("expected increasing sensor time")
    if reverse:
        a, b = b, a
    info = dict(features=0, correspondences=0, inliers=0, dense=0)
    def reject(cause):
        return None, dict(info, status=cause)
    corners = (1800, .0003, 4) if more_features else (700, .007, 8)
    if epipolar:
        corners = (2200, .00015, 4)
    p = cv2.goodFeaturesToTrack(a.gray, *corners, mask=(a.z>0).astype(np.uint8))
    if p is None or len(p)<16:
        return reject("few_features")
    info["features"] = len(p)
    flow = dict(winSize=(21,21), maxLevel=3)
    if more_features:
        flow["minEigThreshold"] = 2.e-5
    if epipolar:
        flow.update(winSize=(31,31), maxLevel=4, minEigThreshold=2.e-5)
    q, s, e = cv2.calcOpticalFlowPyrLK(a.gray,b.gray,p,None,**flow)
    r, t, f = cv2.calcOpticalFlowPyrLK(b.gray,a.gray,q,None,**flow)
    p,q,r = (v.reshape(-1,2) for v in (p,q,r))
    h,w = b.z.shape
    good = ((s*t).ravel()!=0) & (np.linalg.norm(p-r,axis=1)<1.)
    good &= (q[:,0]>=0) & (q[:,0]<w) & (q[:,1]>=0) & (q[:,1]<h)
    if epipolar:
        good &= (e[:,0]<24) & (f[:,0]<24) & (q[:,0]<w-1) & (q[:,1]<h-1)
    p,q = p[good],q[good].astype(float)
    if epipolar and len(p)>=16:
        # Select by flow photometric error, never by a reference pose.
        keep = e[good,0].argsort()[:max(45, int(.40*len(p)))]
        p, q = p[keep], q[keep]
        F, support = cv2.findFundamentalMat(p,q,cv2.USAC_MAGSAC,1.,.999,2500)
        if F is None or support is None:
            return reject("epipolar")
        good = support.ravel() != 0
        p, q = p[good], q[good]
    info["correspondences"] = len(p)
    if len(p)<16:
        return reject("few_matches")
    x,y = np.rint(p).astype(int).T
    obj = xyz(p, a.z[y,x], a.K)
    attempts = 500 if epipolar else 300 if more_features else 150
    ok,rot,tra,subset = cv2.solvePnPRansac(obj, q, b.K, None, iterationsCount=attempts,
                          reprojectionError=2.5, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return reject("pnp")
    idx = subset.ravel()
    info["inliers"] = len(idx)
    if len(idx)<16 or len(idx)<.35*len(p):
        return reject("few_inliers")
    obj,q = obj[idx],q[idx]
    if np.linalg.svd(q-q.mean(0),compute_uv=False)[1] < 10*np.sqrt(len(idx)):
        return reject("narrow_support")
    rot,tra = cv2.solvePnPRefineLM(obj,q,b.K,None,rot,tra)
    T = motion(tra,rot)
    if not np.isfinite(T).all() or transform(obj,T)[:,2].min()<.05:
        return reject("cheirality")
    if refine:
        T,info["dense"] = refine_depth(a,b,T,obj,q)
    p = transform(obj,T)
    if not np.isfinite(p).all() or p[:,2].min()<.05:
        return reject("invalid_refinement")
    info["median_px"] = float(np.median(np.linalg.norm(project(p,b.K)-q,axis=1)))
    if info["median_px"]>1.5:
        return reject("reprojection")
    return (np.linalg.inv(T) if reverse else T), dict(info,status="accepted")


class Tracker:
    """First-camera frame is the world. Rejected frames never advance the reference."""
    def __init__(self, refine=True):
        self.reference = None
        self.pose = np.eye(4)
        self.time = -np.inf
        self.refine = refine

    def push(self, obs):
        if obs.time <= self.time:
            raise ValueError("non-monotonic input")
        self.time = obs.time
        if self.reference is None:
            if np.count_nonzero(obs.z)<16:
                return None, {"status":"no_depth"}
            self.reference = obs
            return self.pose.copy(), {"status":"origin"}
        T, report = register(self.reference, obs, self.refine)
        if T is None:
            return None, report
        self.pose = self.pose @ np.linalg.inv(T)
        self.reference = obs
        return self.pose.copy(), report
