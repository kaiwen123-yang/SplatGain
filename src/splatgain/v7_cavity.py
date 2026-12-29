"""Exact fixed-association elimination over cameras, shared visible atoms, and per-ray depth.

A view observes only the projection k.T @ delta of an old atom's 3-D shift.
That projection replaces the independent scalar u of the ray-local quadratic.
The active old identity is the optical contributor, not the nearest neighbour.
"""
import torch
from .v7_system import normal


def compress(ids,active):
    # Give unmatched rays an inert dummy identity. Never allocate camera x full-map tables.
    addresses,group=torch.unique(torch.where(active,ids,0).flatten(),sorted=True,return_inverse=True)
    return addresses,group.reshape_as(ids)


def add(index,x,n):
    return x.new_zeros(n,*x.shape[index.ndim:]).index_add(0,index.reshape(-1),x.flatten(0,index.ndim-1))


def outer(a,b):
    return a[...,None]*b[...,None,:]


def mat(A,x):
    return (A@x[...,None]).squeeze(-1)


def eye(x,n):
    return torch.eye(n,device=x.device,dtype=x.dtype)


def reduce_new(b,w,active=None):
    # [camera, projected old displacement, new ray depth] is 8-dimensional.
    H,h,C,(a,f,l),rhs=normal(b,w)
    c=C[...,1]
    y=rhs[...,1]
    u=1./f
    A=H-outer(c,c)*u[...,None,None]
    B=C[...,0]+c*(l*u)[...,None]
    D=a-l.square()*u
    r=h-c*(y*u)[...,None]
    s=rhs[...,0]+l*y*u
    if active is not None:
        A=A*active[...,None,None]
        r=r*active[...,None]
        B=B*active[...,None]
        D,s=D*active,s*active
    return A,B,D,r,s,(c,y,f,l)


def local_prior(x,precision,mode):
    # Optionally calibrate the diagonal precision against current ray information.
    # Treat calibration as fixed when deleting a factor from a local linearization.
    if mode=="native":
        return precision
    if mode=="none":
        return precision*0.
    scale={"balanced":1.,"conservative":3.,"light":.25}[mode]
    data=x.sum(1).diagonal(dim1=-2,dim2=-1).detach().clamp_min(8.)
    return data*(.20+precision/4000.)*scale


def solve(b,w,prior,*,leave=False,fixed=False,active=None,ridge=.35,mode="native",chunk_elements=6000000):
    """Exact to the linear solver's tolerance. Precision and gate inputs are held fixed.

    The largest dense block is a 6V x 6V camera system. Old cross blocks can be
    streamed in tiles. For each site, compute only its 7 x 7 posterior marginal.
    """
    A,B,D,r,s,back=reduce_new(b,w,active)
    n,N=s.shape
    ids,idx=compress(b["id"],b["match"])
    count=len(ids)
    k=b["L"][...,:3]*b["match"][...,None]
    base=add(idx,D[...,None,None]*outer(k,k),count)+ridge*eye(A,3)
    rhs=add(idx,s[...,None]*k,count)
    inv=torch.linalg.inv_ex(base).inverse
    frames=torch.arange(n,device=A.device)[:,None].expand(n,N)
    free=((frames[:,0]!=0)&(not fixed)).to(A.dtype)
    H=A.sum(1)
    mu,P=prior
    P=local_prior(A,P,mode)
    diag=H*free[:,None,None]+torch.diag_embed(P+6.)
    # Block diagonal of per-camera Hessians. The first camera is fixed at zero.
    block=(eye(A,n)[:,:,None,None]*diag[:,None]).transpose(1,2).reshape(6*n,6*n)
    right=(r.sum(1)+mu*P)*free[:,None]
    L=outer(k,B)*free[:,None,None,None]
    step=max(1,chunk_elements//(18*n))
    def group(start):
        length=min(step,count-start)
        if length==count:
            address=idx
            time=frames
            loading=L
        else:
            m=(idx>=start)&(idx<start+length)
            address=idx[m]-start
            time=frames[m]
            loading=L[m]
        loc=address*n+time
        C=add(loc,loading,length*n).view(length,n,3,6).transpose(1,2).reshape(length,3,6*n)
        return C,inv[start:start+length]@C
    # No old atom is directly connected to another after eliminating v.
    for start in range(0,count,step):
        C,G=group(start)
        block=block-C.flatten(0,1).T@G.flatten(0,1)
        right=right-(G.flatten(0,1).T@rhs[start:start+step].reshape(-1)).view(n,6)
    block=.5*(block+block.T)
    if leave:
        W=torch.linalg.inv_ex(block).inverse
        x=(W@right.flatten()).view(n,6)
    else:
        x=torch.linalg.solve_ex(block,right.flatten()).result.view(n,6)
    x=x*free[:,None]
    old_rhs=rhs-add(idx,mat(L,x[:,None]),count)
    disp=mat(inv,old_rhs)
    joint=b["g"].new_zeros(len(b["g"]),3).index_copy(0,ids,disp)
    u=(disp[idx]*k).sum(-1)
    c,y,f,l=back
    v=(y-(c*x[:,None]).sum(-1)+l*u)/f
    result=dict(x=x,u=u,v=v,delta=joint,precision=P)
    if not leave:
        return result
    # The exact marginal of camera and scalar old projection at a single observation.
    ar=torch.arange(n,device=A.device)
    cov=W.view(n,6,n,6)[ar,:,ar,:]*free[:,None,None]
    cross=A.new_zeros(n*N,6)
    diag_old=[]
    for start in range(0,count,step):
        C,G=group(start)
        M=G@W
        diag_old.append(inv[start:start+step]+M@G.transpose(-1,-2))
        if count==len(C):
            selected=M.view(len(C),3,n,6)[idx,:,frames,:]
            cross=-(k[...,None]*selected).sum(-2).reshape(-1,6)
        else:
            take=((idx>=start)&(idx<start+len(C))).flatten().nonzero().flatten()
            selected=M.view(len(C),3,n,6)[idx.flatten()[take]-start,:,frames.flatten()[take],:]
            part=-(k.view(-1,3)[take,:,None]*selected).sum(-2)
            cross=cross.index_copy(0,take,part)
    xy=cross.reshape(n,N,6)
    oldvar=(mat(torch.cat(diag_old)[idx],k)*k).sum(-1)
    def couple(X,Y,z):
        top=torch.cat([X,Y[...,None]],-1)
        last=torch.cat([Y,z[...,None]],-1)
        return torch.cat([top,last[...,None,:]],-2)
    V=couple(cov[:,None].expand_as(A),xy,oldvar)
    Q=couple(A,B,D)
    h=torch.cat([r,s[...,None]],-1)
    state=torch.cat([x[:,None].expand_as(r),u[...,None]],-1)
    # If P is the posterior precision, the deleted system is P - E.T Q E.
    # The following uses V = E P^-1 E.T, with E selecting this local pair.
    removed=torch.linalg.solve_ex(eye(A,7)-V@Q,V).result
    residual=mat(Q,state)-h
    alt=state+mat(removed,residual)
    result.update(other=alt[...,:6],old=alt[...,6],variance=removed)
    return result
