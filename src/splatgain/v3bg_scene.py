"""Deterministic RGB-D scenes for the independent orientation and perturbation sweep."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation

LENGTH=.66
WRITES=36
QUERIES=6
K=np.array([[125.,0.,80.10],[0.,127.,59.15],[0.,0.,1.]])
WIDTHS=(8,17,31,53)
ANGLES=(0,23,49,74,90)
TILTS=(0,26)
DEPTHS=(1250,2150)
SOURCES=("sensor","rough","jitter")


@dataclass(frozen=True)
class Scene:
    width_mm:int
    angle:int
    tilt:int
    distance_mm:int
    condition:str

    @property
    def label(self):
        return f"w{self.width_mm}_a{self.angle}_t{self.tilt}_z{self.distance_mm}_{self.condition}"


ALL=tuple(Scene(*items) for items in product(WIDTHS,ANGLES,TILTS,DEPTHS,SOURCES))+tuple(
    Scene(0,a,0,z,c) for a,z,c in product((0,49),DEPTHS,SOURCES))
INDEX={q.label:q for q in ALL}
assert len(INDEX)==252


def frame(q):
    z=q.distance_mm*.001
    # Small displacements change the sampling phase. The mapper receives none of these parameters.
    center=np.array([.038+.032*np.sin(.13*q.angle),-.017+.026*np.cos(.24*q.tilt),z])
    basis=(Rotation.from_euler("z",q.angle,degrees=True)*Rotation.from_euler(
           "y",q.tilt,degrees=True)).as_matrix()
    return center,basis


def trajectory(j,query):
    if not 0<=j<(QUERIES if query else WRITES):
        raise ValueError("index outside declared schedule")
    t=(j+.37)/QUERIES if query else j/WRITES
    phase=2.*np.pi*t
    pos=np.array([.242*np.sin(phase+.42),.106*np.cos(phase*2.-.19),.046*np.cos(phase)])
    T=np.eye(4)
    T[:3,3]=pos
    T[:3,:3]=Rotation.from_euler("xyz",[.34*pos[1],-.53*pos[0],.072*np.cos(phase)]).as_matrix()
    return T


def intrinsics(query):
    c=K.copy()
    if query:
        c[:2,:]*=4.
        c[:2,2]+=1.5
    return c


def observe(q,T,query):
    h,w=(480,640) if query else (120,160)
    v,u=np.mgrid[:h,:w]
    A=intrinsics(query)
    origin=T[:3,3]
    ray=np.stack(((u-A[0,2])/A[0,0],(v-A[1,2])/A[1,1],np.ones((h,w))),axis=2)@T[:3,:3].T
    center,B=frame(q)
    d=(center[2]+1.05-origin[2])/ray[:,:,2]
    x,y=(origin+ray*d[:,:,None])[:,:,:2].transpose(2,0,1)
    pat=np.mod(np.floor(x/.094)-np.floor(y/.108),2.)
    color=np.stack([150.+14*pat,157.+19*pat,137.+8*pat],axis=2)
    z=(center[2]+.58-origin[2])/ray[:,:,2]
    board=origin+ray*z[:,:,None]
    use=(board[:,:,0]>-.39)&(board[:,:,0]<.18)&(abs(board[:,:,1]-.12)<.28)
    color[use]=[81.,98.,145.]
    d[use]=z[use]
    # An independent slanted patch in the background, fully behind the test plane.
    z=(center[2]+.76-origin[2]-.12*origin[0])/(ray[:,:,2]+.12*ray[:,:,0])
    patch=origin+ray*z[:,:,None]
    use=(patch[:,:,0]>.27)&(patch[:,:,0]<.77)&(np.abs(patch[:,:,1]+.16)<.21)&(z<d)
    color[use]=[139.,76.,46.]
    d[use]=z[use]
    f=(center-origin)@B[:,2]/(ray@B[:,2])
    where=(origin-center+ray*f[:,:,None])@B
    thin=(np.abs(where[:,:,0])<q.width_mm*.0005)&(np.abs(where[:,:,1])<LENGTH*.5)&(f>0.)&(f<d)
    d[thin]=f[thin]
    color[thin]=[38.,53.,43.]
    assert np.isfinite(d).all() and d.min()>.3 and d.max()<8.
    return np.rint(color).astype("u1"),d,thin


def sensor(q):
    if q.label not in INDEX:
        raise ValueError("scene not registered")
    rng=np.random.default_rng([20312,q.width_mm,q.angle,q.tilt,q.distance_mm])
    motion=np.random.default_rng([521,q.width_mm,q.angle,q.tilt,q.distance_mm])
    z,rgb,poses=[],[],[]
    for i in range(WRITES):
        T=trajectory(i,False)
        color,d,_=observe(q,T,False)
        amplitude,fraction=(.002,.005) if q.condition=="sensor" else (.007,.035)
        d=d+rng.normal(0.,amplitude,d.shape)
        d[rng.random(d.shape)<fraction]=0.
        c=color+rng.normal(0.,1.7,color.shape)
        z.append(np.rint(d*5000.).astype("<u2"))
        rgb.append(np.rint(c).clip(0,255).astype("u1"))
        if q.condition=="jitter" and i:
            T[:3,3]+=motion.normal(0.,.003,3)
            T[:3,:3]=T[:3,:3]@Rotation.from_rotvec(motion.normal(0.,.0015,3)).as_matrix()
        poses.append(T)
    return np.stack(z),np.stack(rgb),K.copy(),np.stack(poses)


def probes(q,T,thin):
    if not q.width_mm:
        return None
    center,B=frame(q)
    u=q.width_mm*.0005+.010
    levels=np.linspace(-.285,.285,81)
    y,x=np.meshgrid(levels,[-u,0.,u],indexing="ij")
    p=center+x[:,:,None]*B[:,0]+y[:,:,None]*B[:,1]
    local=(p-T[:3,3])@T[:3,:3]
    A=intrinsics(True)
    uv=np.rint(local[:,:,:2]/local[:,:,2:]*A.diagonal()[:2]+A[:2,2]).astype(int)
    assert uv.min()>=0 and (uv<[640,480]).all()
    px,py=uv.transpose(2,0,1)
    label=thin[py,px]
    visible=label[:,1]&~label[:,0]&~label[:,2]
    return py,px,visible


def section(z,d,marks):
    if marks is None:
        return dict(rows=0,resolvable=0,axis=0,sides=0,three=0)
    y,x,visible=marks
    used=z[y,x]
    true=d[y,x]
    accepted=(used>0.)&(abs(used-true)<=.1)
    first=accepted[:,1]&visible
    second=accepted[:,0]&accepted[:,2]&visible
    structure=(used[:,0]>used[:,1]+.1)&(used[:,2]>used[:,1]+.1)
    return dict(rows=len(visible),resolvable=int(visible.sum()),axis=int(first.sum()),
                sides=int(second.sum()),three=int((first&second&structure).sum()))
