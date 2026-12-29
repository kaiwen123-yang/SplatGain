"""Shared camera, patch-local splat footprints and per-ray optical admissions.

The camera is shared by a packet of patches. An old column is shared across all
rays in its patch. Admission is eliminated first. Delete both rows of the same
ray together when asking what the other rays would predict at that location.
"""
import torch


def eye(x,n):
    return torch.eye(n,dtype=x.dtype,device=x.device)


def column(x):
    return x.unsqueeze(-1)


def outer(x):
    return column(x)@x.unsqueeze(-2)


def multiply(A,x):
    return (A@column(x)).squeeze(-1)


def inverse(H):
    return torch.linalg.inv_ex(H,check_errors=False)[0]


def joint(A,B,f,y,prior,cam_reg,old_reg,new_reg,*,self_response=True):
    """Solve weighted [A c + B o + f u - y] with diagonal positive damping.

    All ray-dependent arguments have a batch, patch and ray dimension.
    For the deletion identity, f and y share their final two-vector dimension.
    """
    dc,do=A.shape[-1],B.shape[-1]
    den=f.square().sum(-1)+new_reg
    absorb=outer(f)/den[...,None,None]
    projection=eye(y,2)-absorb
    R=torch.cat([A,B,column(y)],-1)
    reduced=(projection@R).flatten(-3,-2)
    matrix=R.flatten(-3,-2).transpose(-1,-2)@reduced
    # Accumulate the per-patch systems on the same camera block.
    ac=matrix[...,:dc,:dc]
    cross=matrix[...,dc:-1,:dc]
    old=matrix[...,dc:-1,dc:-1]+torch.diag_embed(old_reg)
    right=matrix[...,dc:-1,-1]
    K=inverse(old)
    t=K@cross
    local=multiply(K,right)
    camera=(ac-cross.transpose(-1,-2)@t).sum(1)+torch.diag_embed(cam_reg)
    target=(matrix[...,:dc,-1]-multiply(cross.transpose(-1,-2),local)).sum(1)+cam_reg*prior
    P=inverse(camera)
    c=multiply(P,target)
    o=local-multiply(t,c[:,None])
    cm=multiply(A,c[:,None,None])
    om=multiply(B,o[:,:,None])
    gap=y-cm-om
    u=(gap*f).sum(-1)/den
    nm=u[...,None]*f
    residual=gap-nm
    if self_response:
        # Covariance of the prediction from the camera and old variables.
        # The private variable u has already been Schur-eliminated in projection.
        E=A-B@t[:,:,None]
        response=(E@P[:,None,None]@E.transpose(-1,-2)+B@K[:,:,None]@B.transpose(-1,-2))
        leverage=response@projection
        # Non-symmetric in measurement coordinates. Invert the complete 2x2 block.
        h=eye(y,2)-leverage
        a,b,d,e=h.flatten(-2).unbind(-1)
        det=(a*e-b*d).clamp_min(1.e-8)
        x,z=gap.unbind(-1)
        leave=torch.stack([e*x-b*z,a*z-d*x],-1)/det[...,None]
        gradient=multiply(projection,leave)
        sensitivity=multiply(E.transpose(-1,-2),gradient)
        answered=cm-multiply(A,multiply(P[:,None,None],sensitivity))
        by_old=y-leave-answered
        diagonal=leverage.diagonal(dim1=-2,dim2=-1)
    else:
        answered,by_old,leave,diagonal=cm,om,gap,gap*0.
    return dict(pose=c,old=o,birth=u,camera_motion=cm,old_motion=om,admission=nm,
                residual=residual,prior_gap=gap,other_camera=answered,other_old=by_old,
                unseen=leave,leverage=diagonal)


def solve(raw,b,deleted=True):
    """Generate continuous optical targets and damping from all ray hypotheses."""
    raw=raw.float()
    visible=b["render"].float()
    p=b["levels"].float()
    z,a=visible[...,3],visible[...,4]
    f,r=p[...,2],p[...,5]
    allowed=(f>.25)&(r>f+.1)
    valid=b["trust"]&(f>.25)
    role=raw[...,3:7].softmax(-1)
    distribution=raw[...,:3].softmax(-1)
    first=(f>.25).float()*distribution[...,0]
    back=allowed.float()*distribution[...,1]
    target=first*(f-z)+back*(r-z)
    support=(first+back)*(.85-a).clamp_min(0.)
    innovation=torch.stack([target+.035*raw[...,7].tanh(),support+.08*raw[...,8].tanh()],-1)
    weight=(.2+1.8*raw[...,9:11].sigmoid())*raw.new_tensor([8.,2.])
    weight=weight*valid[...,None]
    A=b["camera"].float().clamp(-.60,.60)*weight[...,None]
    B=b["previous"].float().clamp(-1.5,1.5)*weight[...,None]
    source=b["insert"].float().clamp(-1.5,1.5)
    mix=(back/(first+back+.0001))[...,None]
    new=(source[...,0]*(1.-mix)+source[...,1]*mix)*weight
    y=innovation.clamp(-1.,1.)*weight
    a0=raw[...,14:20].mean((1,2)).tanh()*1.5
    damping=(6.+90.*raw[...,13].mean((1,2)).sigmoid())[:,None].expand_as(a0)
    lam_old=.55+12.*raw[...,11].mean(-1).sigmoid()*(1.-.75*role[...,2].mean(-1))
    lam_old=lam_old[...,None].expand(*lam_old.shape,B.shape[-1])
    lam_new=.35+7.*raw[...,12].sigmoid()*(1.-.75*role[...,3])
    system=joint(A,B,new,y,a0,damping,lam_old,lam_new,self_response=deleted)
    terms=[system[k]for k in ("camera_motion","old_motion","admission","residual","prior_gap",
                       "other_camera","other_old","unseen","leverage")]
    features=torch.cat([*terms,y,system["birth"][...,None],role,distribution],-1)
    system["message"]=features.asinh()
    return system
