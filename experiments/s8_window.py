"""Real, observation-only joint RGB-D proposal on a cloned SeedMap prefix."""
from copy import copy
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"src")]
from experiments.s7_cross import matches, pick, low, compose
from experiments.s7_refresh import commit
from splatgain.birth import pixels
from splatgain.real.metrics import _edges
from splatgain.real.sequence import digest
from splatgain.window import ACTIONS, UNITS, camera, optimize


def center(frame):
    """Same sensor-only region for all clones. Prefer visible boundaries with depth."""
    z = frame.depth
    valid = (z>=.12)&(z<=8.)
    if z.shape!=(120,160):
        raise ValueError("expected stride 4 VGA")
    score = _edges(z,valid,.10).astype(float)+.10*valid
    blocks = score.reshape(6,20,8,20).sum((1,3))
    y,x = np.unravel_index(blocks.argmax(),blocks.shape)
    return np.array([20*x+10,20*y+10])


def crop(view, middle):
    x,y = np.clip(np.rint(middle).astype(int),[10,10],[150,110])
    ix = np.s_[y-10:y+10,x-10:x+10]
    K = view.K.copy()
    K[:2,2] -= [x-10,y-10]
    return replace(view,K=K,rgb=view.rgb[ix],depth=view.depth[ix])


def old_members(field,view,mid):
    x,y,z,vis = pixels(field["center"],view)
    dx,dy = x-mid[0],y-mid[1]
    d = view.depth[y,x]
    patch = vis & (dx>=-10)&(dx<10)&(dy>=-10)&(dy<10)
    surface = patch & (d>=.12)&(d<=8.)&(np.abs(z-d)<.10)
    return surface,patch & (abs(dx)<=2)&(abs(dy)<=8)


def alter(before,view,mid,shift,missing):
    """Only the case generator knows these interventions."""
    import torch
    from splatgain.anisotropic import Gaussians
    state = {k:v.numpy() for k,v in vars(before.field).items()}
    surface,strip = old_members(state,view,mid)
    retained = ~strip if missing else np.ones_like(strip)
    changed = {k:v[retained] for k,v in state.items()}
    source_ids = changed["ids"].copy()
    changed["ids"] = np.arange(len(source_ids),dtype=np.int64)
    moved = surface[retained]
    changed["center"][moved] += shift*changed["orientation"][moved,:,2]
    out = copy(before)
    out.field = Gaussians(**{k:torch.from_numpy(v) for k,v in changed.items()})
    out.counts = before.counts[retained].copy()
    return out,source_ids


def links(old,new,T):
    """Observed 3-D to 2-D tracks tying the camera to the prior frame."""
    import cv2
    from splatgain.odometry import Observation, xyz
    a,b = (Observation.from_rgbd(f.time,f.K,f.rgb,f.depth) for f in (old,new))
    p = cv2.goodFeaturesToTrack(a.gray,400,.008,9,mask=(a.z>0).astype(np.uint8))
    if p is None:
        return np.zeros((0,3)),np.zeros((0,2))
    q,s,_ = cv2.calcOpticalFlowPyrLK(a.gray,b.gray,p,None,winSize=(21,21),maxLevel=3)
    u,t,_ = cv2.calcOpticalFlowPyrLK(b.gray,a.gray,q,None,winSize=(21,21),maxLevel=3)
    p,q,u = [x.reshape(-1,2) for x in (p,q,u)]
    use = ((s*t).ravel()!=0)&(np.linalg.norm(p-u,axis=1)<.75)
    use &= ((q>=[0,0])&(q<[640,480])).all(1)
    x,y = np.rint(p[use]).astype(int).T
    obj = xyz(p[use],a.z[y,x],a.K)
    return obj@T[:3,:3].T+T[:3,3], (q[use].astype(float)-1.)/4.


def observations(view,image):
    """Use measured RGB and depth. No target for invalid depth."""
    z = view.depth.astype(float)
    good = (z>=.12)&(z<=8.)
    rgb = (view.rgb-image[...,:3])/.16
    opacity = image[...,4]
    moment = (opacity[good]*z[good]-image[...,3][good])/.04
    return np.concatenate((rgb.ravel(), moment, (1.-opacity[good])/.6))


def adjust(before,members,x):
    import torch
    working = copy(before)
    center = before.field.center.clone()
    scale = before.field.log_scale.clone()
    idx = torch.from_numpy(members)
    center[idx] += float(UNITS[6]*x[6])*before.field.orientation[idx,:,2]
    scale[idx,:2] += float(UNITS[7]*x[7])
    working.field = replace(before.field,center=center,log_scale=scale)
    return working


class Window:
    """Profile disjoint depth groups while holding all physical identities fixed."""
    def __init__(self,before,view,history,mid,tracks,backend):
        self.before,self.view,self.history = before,view,history
        self.backend,self.tracks = backend,tracks
        self.match = matches(before,view)
        self.new = pick(self.match[2],before.max_additions,0)
        state = compose(before,view,self.match,self.new,True)
        self.surface,_ = old_members({"center":before.field.center.numpy()},view,mid)
        y,x = np.unravel_index(self.new,view.size)
        self.labels = np.full(len(x),-1)
        inside = (x>=mid[0]-10)&(x<mid[0]+10)&(y>=mid[1]-10)&(y<mid[1]+10)
        z = view.depth[y,x]
        if inside.any():
            self.labels[inside] = (z[inside]>np.median(z[inside])).astype(int)
        self.visible = [(self.labels==k).any() for k in (0,1)]
        self.current = crop(view,mid)
        d = self.current.depth
        valid = d[(d>=.12)&(d<=8.)]
        xyz = np.linalg.solve(view.K,np.r_[mid,1.])*(np.median(valid) if valid.size else 1.)
        world = view.pose[:3,:3]@xyz+view.pose[:3,3]
        ref = history.K@history.pose[:3,:3].T@(world-history.pose[:3,3])
        self.previous = crop(history,ref[:2]/max(.05,ref[2]))
        # Fixed support only for the local fitting model, never for held scoring.
        n = len(before.counts)
        support = np.zeros(n+len(z),bool)
        for v in (self.current,self.previous):
            p = ((state["center"]-v.pose[:3,3])@v.pose[:3,:3])@v.K.T
            uv = p[:,:2]/np.maximum(.05,p[:,2:])
            support |= (p[:,2]>.05)&((uv>=-9)&(uv<29)).all(1)
        support[n:] |= inside
        self.base = {k:v[support].astype(float) if k!="ids" else v[support] for k,v in state.items()}
        self.groups = np.r_[np.full(n,-1),self.labels][support]
        self.born = np.arange(n+len(z))[support]>=n
        self.moved = np.r_[self.surface,np.zeros(len(x),bool)][support]
        ids,uv,_ = self.match
        local = np.zeros((n+len(z),3))
        w = np.r_[np.zeros(n),np.ones(len(z))]
        w[ids] = 1./(before.counts[ids]+1)
        yy,xx = np.unravel_index(np.r_[uv,self.new],view.size)
        local[np.r_[ids,np.arange(n,n+len(z))]] = (
            np.column_stack((xx,yy,np.ones(len(xx))))@np.linalg.inv(view.K).T
            *view.depth[yy,xx,None])
        self.local,self.w = local[support],w[support,None]
        self.stamp = digest(ids,uv,self.new,self.labels,self.surface,view.pose)
        self.calls = 0

    def active(self,bits):
        return (self.labels<0)|bits[self.labels].astype(bool)

    def write(self,choice):
        x = choice.x
        view = replace(self.view,pose=camera(self.view.pose,x))
        work = adjust(self.before,self.surface,x)
        return commit(work,view,self.match,self.new[self.active(ACTIONS[choice.action])]),view.pose

    def field(self,x,bits):
        T0 = self.view.pose
        T = camera(T0,x)
        R = T[:3,:3]@T0[:3,:3].T
        delta = self.local@(T[:3,:3]-T0[:3,:3]).T+(T[:3,3]-T0[:3,3])
        state = dict(self.base)
        state["center"] = self.base["center"] + delta*self.w
        state["orientation"] = self.base["orientation"].copy()
        state["orientation"][self.born] = R@state["orientation"][self.born]
        m = self.moved
        state["center"][m] += (x[6]*UNITS[6])*(1.-self.w[m])*state["orientation"][m,:,2]
        state["log_scale"] = self.base["log_scale"].copy()
        state["log_scale"][m,:2] += x[7]*UNITS[7]
        idx = (self.groups<0)|bits[self.groups].astype(bool)
        return {k:v[idx] for k,v in state.items()}, T

    def residual(self,x,bits):
        self.calls += 1
        state,T = self.field(x,bits)
        rows = []
        for view,pose in ((self.current,T),(self.previous,self.previous.pose)):
            image = self.backend(state,view.K,pose,view.size)[0]
            rows.append(observations(view,image))
        points,uv = self.tracks
        p = ((points-T[:3,3])@T[:3,:3])@self.view.K.T
        rows.append(((uv-p[:,:2]/np.maximum(.12,p[:,2:]))/.45).ravel())
        return np.concatenate(rows)

    def solve(self,steps=2):
        return optimize(self.residual,self.visible,steps)
