"""Gravity-preserving graph on sparse odometry knots. No equality of lap endpoints."""
import numpy as np
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def yaw(R):
    return np.arctan2(R[...,0,2]-R[...,2,0],R[...,0,0]+R[...,2,2])


def wrap(a):
    return np.arctan2(np.sin(a),np.cos(a))


def ry(a):
    return Rotation.from_rotvec(np.asarray(a)[...,None]*np.array([0.,1.,0.])).as_matrix()


def constrained(T):
    A=np.eye(4)
    A[:3,:3]=ry(yaw(T[:3,:3]))
    A[:3,3]=T[:3,3]
    return A


def pivot(points):
    """Project a relative rotation about the measured match, not a distant world origin."""
    if not points:
        raise ValueError('no pivot')
    target,source,_=max(points,key=lambda x:x[2])
    A=constrained(target@np.linalg.inv(source))
    A[:3,3]=target[:3,3]-A[:3,:3]@source[:3,3]
    # A yaw never changes height, so all independent inter-lap links constrain one offset.
    A[1,3]=np.median([dest[1,3]-src[1,3] for dest,src,_ in points])
    return A


def measured_edge(A,B,M):
    return np.r_[A[:3,:3]@M[:3,3],yaw(A[:3,:3]@M[:3,:3]@B[:3,:3].T)]


def system(T,edges,state,sigma):
    """Edges go from an earlier state to a later one; index 0 is a fixed world frame."""
    i,j,z,robust=edges
    P=T[:,:3,3]+state[:,:3]
    d=(ry(state[i,3])@z[:,:3,None])[...,0]
    e=np.c_[P[j]-P[i]-d,wrap(state[j,3]-state[i,3]-z[:,3])]
    w=1./sigma
    sq=np.sum((e*w)**2,axis=1)
    w=w*np.where(robust,1/np.sqrt(1+sq/16.),1.)[:,None]
    # Soft gravity and wall-orientation priors. Global translation and yaw are fixed at the gauge node.
    prior=np.tile([0.,1./.09,0.,1./.075],(len(state),1))
    prior[0]=1.e5
    a=np.arange(e.size)
    b=np.tile(np.arange(4),len(i))
    r0=np.arange(len(i))*4
    p=np.arange(state.size)
    values=np.r_[-w.ravel(),w.ravel(),-d[:,2]*w[:,0],d[:,0]*w[:,2],prior.ravel()]
    r=np.r_[a,a,r0,r0+2,e.size+p]
    c=np.r_[np.repeat(i*4,4)+b,np.repeat(j*4,4)+b,i*4+3,i*4+3,p]
    J=coo_matrix((values,(r,c)),shape=(e.size+len(p),len(p))).tocsr()
    obj=np.where(robust,16.*np.log1p(sq/16.),sq).sum()+np.sum((prior*state)**2)
    return J,np.r_[(e*w).ravel(),(prior*state).ravel()],obj


def optimise(T,records,absolute=False):
    if not records:raise ValueError('no constraints')
    i,j,z,mode=map(np.asarray,zip(*records,strict=True))
    if not (mode>0).any():raise ValueError('unconstrained traversal')
    state=np.zeros((len(T),4))
    sigma=np.array([[.046,.038,.046,.014],[.050,.050,.050,.023],[.045,.05,.045,.025]])[mode]
    used=0
    for robust in (np.zeros(len(i),bool),mode>0):
        edges=i,j,z,robust
        lam=1.e-3
        for _ in range(15):
            J,f,cost=system(T,edges,state,sigma)
            dx=spsolve(J.T@J+lam*eye(state.size),-J.T@f).reshape(-1,4)
            if not np.isfinite(dx).all():raise ValueError('graph divergence')
            if abs(dx).max()<1.e-7:break
            dx[0]=0
            test=state+dx
            if system(T,edges,test,sigma)[-1]<cost:
                state=test
                used+=1
                lam*=.3
            else:
                lam*=10.
    result=T.copy()
    result[:,:3,3]+=state[:,:3]
    result[:,:3,:3]=ry(state[:,3])@T[:,:3,:3]
    return result,used


def bridge_consensus(poses,first,second,candidates):
    """Bring independent image pairs to one common pair of endpoints and collapse correlated votes."""
    if not candidates:return None,dict(candidates=0,support=0,accepted=0)
    mapped=np.stack([np.linalg.solve(poses[first],poses[a])@M@np.linalg.solve(poses[b],poses[second])
                    for a,b,M,v in candidates])
    rel=np.linalg.inv(mapped[:,None])@mapped[None]
    d=np.linalg.norm(rel[:,:,:3,3],axis=2)
    angle=np.arccos(np.clip((np.trace(rel[:,:,:3,:3],axis1=-2,axis2=-1)-1)*.5,-1.,1.))
    near=(d<=.12)&(angle<=np.deg2rad(4.))
    best=np.lexsort(((d+.5*angle).sum(1),-near.sum(1)))[0]
    ok=near[best]
    rows=[q for q,x in zip(candidates,ok,strict=True) if x]
    independent=min(len({v[j] for v in rows}) for j in (0,1))
    accepted=len(rows)>=5 and independent>=3 and len(rows)*2>=len(mapped)
    return (mapped[best] if accepted else None),dict(candidates=len(mapped),support=len(rows),accepted=int(accepted))
