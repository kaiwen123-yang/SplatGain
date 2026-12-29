"""Robust write-to-write agreement. No initial-pose metadata outside the supplied input."""
import numpy as np
from scipy.spatial.transform import Rotation


def skew(p):
    x,y,z=p.T
    zero=x*0.
    return np.stack([zero,-z,y,z,zero,-x,-y,x,zero],1).reshape(-1,3,3)


def relative(T,edges):
    i,j=edges[:,:2].astype(int).T
    pair=edges[:,2:11].reshape(-1,3,3)
    baseline=(T[j,:3,:3]@edges[:,11:14,None])[...,0]
    r=(T[j,:3,:3]@pair)@T[i,:3,:3].transpose(0,2,1)
    angle=Rotation.from_matrix(r).as_rotvec()/.01
    offset=(T[j,:3,3]+baseline-T[i,:3,3])/.02
    values=np.column_stack([offset,angle])
    A=np.tile(-np.eye(6),(len(i),1,1))
    A[:,:3,3:]=.5*skew(baseline)
    return i,j,A,values


def reliability(e):
    count,total,error,spread,depth=e[:,14:].T
    score=(np.minimum(1.,count/55.)*np.minimum(1.,count/(total*.65))*
           np.minimum(1.,spread/(depth*.12))/(1+(error/.55)**2))
    return score


def assemble(n,i,j,A,b,w,reg):
    """Build block normal matrix for x_i + A_ij x_j = b_ij."""
    eye=np.eye(6)
    H=np.zeros((n,n,6,6))
    h=np.zeros((n,6))
    w=w[:,None,None]
    np.add.at(H,(i,i),w*eye)
    np.add.at(H,(j,j),w*(A.transpose(0,2,1)@A))
    np.add.at(H,(i,j),w*A)
    np.add.at(H,(j,i),w*A.transpose(0,2,1))
    np.add.at(h,i,w[:,:,0]*b)
    np.add.at(h,j,w[:,:,0]*(A.transpose(0,2,1)@b[...,None])[...,0])
    H[np.arange(n),np.arange(n)]+=reg[:,None,None]*eye
    return H.transpose(0,2,1,3).reshape(n*6,n*6),h.ravel()


def correct(T,x):
    U=T.copy()
    U[:,:3,3]+=.02*x[:,:3]
    U[:,:3,:3]=Rotation.from_rotvec(.01*x[:,3:]).as_matrix()@T[:,:3,:3]
    return U


def graph(T,edges,reg=.15):
    n=len(T)
    x=np.zeros((n,6))
    stats=np.zeros((n,6))
    if not len(edges):
        return x,stats
    i,j,A,b=relative(T,edges)
    strength=reliability(edges)
    length=np.linalg.norm(b,axis=1)
    strength*=np.minimum(1.,(7./np.maximum(length,.01))**4)
    for scale in (3.,1.6,.8,.65,.65):
        err=x[i]+(A@x[j,:,None])[...,0]-b
        w=strength/np.sqrt(1+(np.linalg.norm(err,axis=1)/scale)**2)
        penalty=reg/np.sqrt(1+(np.linalg.norm(x,axis=1)/.6)**2)
        S,h=assemble(n,i,j,A,b,w,penalty)
        x[1:]=np.linalg.solve(S[6:,6:],h[6:]).reshape(-1,6)
    err=x[i]+(A@x[j,:,None])[...,0]-b
    residual=np.linalg.norm(err,axis=1)
    for ix in (i,j):
        np.add.at(stats,ix,np.stack([w,strength,strength*length,strength*residual,
                   strength*(length-residual),(strength>.12).astype(float)],axis=1))
    stats[:,2:5]/=np.maximum(stats[:,1:2],.001)
    return x,stats


def trust(x,stats):
    mag=np.linalg.norm(x,axis=-1)
    gain=stats[:,4]
    weight=np.clip(stats[:,0]/.15,0,1)*np.clip((mag-.45)/.8,0,1)
    weight*=np.clip((gain-.15)/.7,0,1)*np.minimum(1.,stats[:,5]/2.)
    return x*weight[:,None]
