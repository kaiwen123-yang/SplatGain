"""Per-ray upper radii for quantized, axisymmetric splats."""
import numpy as np
from .v3x_compact import normals
from hashlib import sha256
from .v3x_compact import DTYPE,unpack

FLOOR=.09


def thickness(M,v,c):
    """Squared Mahalanobis distance under c M + FLOOR I. M in (xx,xy,yy) form."""
    X,Y=v.T
    a,b,d=M.T
    xx,yy,xy=a*c+FLOOR,d*c+FLOOR,b*c
    return (X*X*yy+Y*Y*xx-2.*X*Y*xy)/(xx*yy-xy*xy)


def threshold(M,v,peak,cap):
    """Largest squared scale satisfying a per-splat opacity limit.

    Negative one means that even the screen-space floor would violate the
    bound. In that case turning the peak off is the only supported edit.
    """
    n=len(peak)
    if (M.shape!=(n,3) or v.shape!=(n,2) or peak.shape!=(n,) or cap.shape!=(n,)
        or (peak<0.).any() or (peak>1.).any() or (cap<=0.).any() or (cap>=1.).any()
        or not all(np.isfinite(q).all() for q in (M,v,peak,cap))):
        raise ValueError("invalid opacity problem")
    a,b,d=M.T
    X,Y=v.T
    determinant=a*d-b*b
    if (a<=0.).any() or (d<=0.).any() or (determinant<=0.).any():
        raise ValueError("positive projected covariance required")
    q=np.maximum(0.,2.*np.log(np.maximum(peak,cap)/cap))
    A=q*determinant
    B=q*FLOOR*(a+d)-(X*X*d+Y*Y*a-2.*X*Y*b)
    C=q*FLOOR**2-FLOOR*(X*X+Y*Y)
    # If C <= 0 and the unit scale fails, there is a unique admissible positive boundary.
    limited=(A+B+C>0.)&(C<0.)&(A>0.)
    root=np.sqrt(np.maximum(B*B-4.*A*C,0.))
    bound=np.ones_like(q)
    i=limited&(B>=0.)
    bound[i]=-2.*C[i]/(B[i]+root[i])
    i=limited&~i
    bound[i]=(root[i]-B[i])/(2.*A[i])
    bound[C>=0.]=-1.
    bound[q==0.]=1.
    return np.clip(bound,-1.,1.)


def covariance(points,indices,poses,K,shape=(480,640)):
    """Full-resolution 2-D footprint before the pixel variance floor."""
    R=poses[indices,:3,:3]
    center=np.einsum("ni,nij->nj",points[:,:3]-poses[indices,:3,3],R)
    normal=np.einsum("ni,nij->nj",normals(points.astype("d")),R)
    z=center[:,2]
    if (z<=.05).any():
        raise ValueError("non-projectable center")
    u,v=(center[:,:2]/z[:,None]).T
    fx,fy=K[0,0],K[1,1]
    px,py=K[0,2],K[1,2]
    xy=np.column_stack((u*fx+px,v*fy+py))
    # All clipped samples are evaluated in the central field of view.
    height,width=shape
    u=u.clip((-.15*width-px-.5)/fx,(width+.15*width-px-.5)/fx)
    v=v.clip((-.15*height-py-.5)/fy,(height+.15*height-py-.5)/fy)
    nx,ny,nz=normal.T
    X=nx-u*nz
    Y=ny-v*nz
    r=1.-(points[:,9].astype("d")/points[:,7])**2
    sx,sy=points[:,7]*fx/z,points[:,7]*fy/z
    M=np.stack([sx*sx*(1.+u*u-r*X*X),sx*sy*(u*v-r*X*Y),sy*sy*(1.+v*v-r*Y*Y)],axis=1)
    return xy,z,M


def below(x):
    """Round a positive physical scale downward to the SG16 representable grid."""
    y=x.astype("<f2")
    return np.where(y.astype("d")>x,np.nextafter(y,np.float16(0.)),y).astype("<f2")


def patch(source,limits,*,policy="scale"):
    """Keep the existing coordinate box and all unrelated rows bitwise intact."""
    g=unpack(source)
    if (limits.shape!=(len(g),) or (limits>1.).any() or not np.isfinite(limits).all()
            or policy not in ("scale","erase","half")):
        raise ValueError("invalid physical edit")
    raw=bytearray(source[:-32])
    table=np.frombuffer(raw,DTYPE,offset=40)
    active=(limits<1.)&(g[:,10]>0.)
    val=limits[active].copy()
    if policy=="half":
        val=np.maximum(.25,val)
    target=below(np.sqrt(np.maximum(val[:,None],0.))*table["s"][active].astype("d"))
    disabled=(target.min(axis=1)<=0.)|(val<=0.)|(policy=="erase")
    locations=np.flatnonzero(active)
    table["s"][locations[~disabled]]=target[~disabled]
    table["alpha"][locations[disabled]]=0
    result=bytes(raw)+sha256(raw).digest()
    q=unpack(result)
    assert np.array_equal(q[~active],g[~active])
    assert np.array_equal(g[:,:7],q[:,:7]) and np.array_equal(g[:,11:],q[:,11:])
    return result
