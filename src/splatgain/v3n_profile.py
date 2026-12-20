"""Profile a common six-dimensional view and conditional normal shifts of retained pairs."""
from dataclasses import replace
import numpy as np
import torch
from scipy.spatial.transform import Rotation


class Profile:
    """Sum of per-group quadratic factors. Eliminate 1D plane offsets before the shared view."""
    def __init__(self,A,b,r,U,w,editable,pose=True):
        # A [G,R,6], B [G,R], U [G,R]. The no-edit state also gets a feasible camera update.
        self.pose=pose
        self.n=len(r)
        if not pose:A=A*0.
        At=A.transpose(0,2,1)*w[:,None,:]
        self.H=(At@A).sum(0)+np.diag([1/.012**2]*3+[1/.006**2]*3)
        self.g=(At@r[...,None]).sum(0).ravel()
        self.c=(w*r*r).sum()
        self.u=(At@U[...,None])[...,0]
        self.z=(U*w*(r-b)).sum(1)
        self.inv=editable.astype(float)/((w*U*U).sum(1)+1/.008**2)
        self.dH=-self.u[:,:,None]*self.u[:,None,:]*self.inv[:,None,None]
        self.dg=-(At@b[...,None])[...,0]-self.u*(self.inv*self.z)[:,None]
        self.dc=(w*((r-b)**2-r**2)).sum(1)-self.z**2*self.inv

    def evaluate(self,mask):
        mask=np.asarray(mask,dtype='d').reshape(-1,self.n)
        H=self.H+(mask@self.dH.reshape(self.n,36)).reshape(-1,6,6)
        g=self.g+mask@self.dg
        x=np.linalg.solve(H,g[...,None])[...,0]
        d=(self.z[None]-x@self.u.T)*self.inv[None]*mask
        value=.5*(self.c+mask@self.dc-(x*g).sum(1))
        return value,x,d

    def select(self,active,utility,remove):
        # Conditional marginal changes after revising the shared pose for each deletion.
        active=np.asarray(active,bool).copy()
        eye=np.eye(self.n,dtype=bool)
        for _ in range(remove):
            ids=np.flatnonzero(active)
            leave=active[None]&~eye[ids]
            penalty=self.evaluate(leave)[0]
            # A better measurement score makes dropping the group more expensive.
            pick=np.argmin(utility[ids]+.1*(penalty-penalty.min()))
            active[ids[pick]]=False
        return active

    def bounded(self,mask):
        _,x,d=self.evaluate(mask)
        x=x[0]
        x[:3]*=min(1.,.02/max(1.e-12,np.linalg.norm(x[:3])))
        x[3:]*=min(1.,np.deg2rad(1.)/max(1.e-12,np.linalg.norm(x[3:])))
        return x,np.clip(d[0],-.006,.006)


def linearize(x,view,base,changed,allow,pose=True):
    # Each measured template belongs to its originating pair. Overlap between templates
    # is an approximation. Camera motion can explain correlated depth residuals.
    alpha=base[...,4]
    z=base[...,3]/alpha.clamp_min(1e-5)
    q=changed[...,3]/changed[...,4].clamp_min(1e-5)
    lens=view['lens']
    uv=(view['uv']-lens[2:])/lens[:2]
    ray=torch.cat([uv,torch.ones_like(z[...,None])],2)
    n=view['normal'][:,None].expand_as(ray)
    along=(ray*n).sum(2)
    truth=view['obs'][...,3]
    mask=(view['inside'].bool()&(truth>.3)&(truth<8.)&(alpha>=.5)&
          (changed[...,4]>=.5)&((z-truth).abs()<.12)&(along.abs()>.2))
    P=ray*z[...,None]
    A=torch.cat([n,torch.cross(P,n,dim=2)],2)
    dirs=x['p'][:,3:12].reshape(-1,2,3,3)[:,:,:,2]
    m=dirs[:,0]+torch.sign((dirs[:,0]*dirs[:,1]).sum(1,keepdim=True))*dirs[:,1]
    m=torch.nn.functional.normalize(m,dim=1)
    U=(n*(m@view['T'][:3,:3]).repeat_interleave(2,0)[:,None,:]).sum(2)
    b=((q-z)*along).clamp(-.12,.12)
    r=(truth-z)*along
    w=mask.float()/(.03**2+r.square())
    g=len(m)
    def flat(t):return t.double().numpy().reshape(g,-1)
    return Profile(flat(A).reshape(g,-1,6),flat(b),flat(r),flat(U),flat(w),allow,pose),m


def camera(frame,delta):
    D=np.eye(4)
    D[:3,:3]=Rotation.from_rotvec(delta[3:]).as_matrix()
    D[:3,3]=delta[:3]
    return replace(frame,pose=frame.pose@np.linalg.inv(D))


def translate(table,normal,steps,keep):
    # Integrate plane and discrete changes in a single write. Never move a removed contribution.
    out=table.clone()
    i=torch.where(keep>=0)[0]
    shift=normal*torch.as_tensor(steps,dtype=normal.dtype)[:,None]
    out[i,keep[i],:,:3]+=shift[i,None,:]
    return out
