"""Use the mixed second difference of the minimized optical objective as an attention bias.

Within one patch both camera and old columns participate. Cameras share
information with the other patches through the same marginalized precision.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .v7_aperture_net import physical,WIDTH
from .v7_aperture_solve import eye,outer,inverse
from .v7_observed_net import Observed,solve,MEASURE

KINDS=("joint","pooled","scrambled","detached")


def kernels(A,B,new,D,pose_w,old_w,new_w):
    """D is a two-row target change. Return -pairwise mixed costs on a common patch."""
    w=eye(new,2)-outer(new)/(new.square().sum(-1)+new_w)[...,None,None]
    J=torch.cat([A,B],-1)
    system=J.flatten(-3,-2).transpose(-1,-2)@(w@J).flatten(-3,-2)
    r=A.size(-1)
    block=system[...,:r,:r]
    cross=system[...,r:,:r]
    K=inverse(system[...,r:,r:]+torch.diag_embed(old_w))
    U=K@cross
    P=inverse((block-cross.transpose(-1,-2)@U).sum(1)+torch.diag_embed(pose_w))
    # The minimized Hessian of the target is W-W X H^{-1} X^T W.
    # Its off-ray blocks come entirely from the shared inverse term.
    d=(D[...,None,:]@w)
    old=(d@B).squeeze(-2)
    camera=(d@A).squeeze(-2)-old@U
    direct=(old@K)@old.transpose(-1,-2)
    global_motion=(camera@P[:,None])@camera.transpose(-1,-2)
    return global_motion,direct


def evidence(raw,b):
    """Reproduce L's optical precision at the first solve and test a depth-layer switch."""
    p=b["levels"].float()
    f,r=p[...,2],p[...,5]
    truth=(f>.25)&b["trust"]
    role=raw[...,3:7].softmax(-1)
    layer=raw[...,:3].softmax(-1)
    left=layer[...,0]*(f>.25)
    right=layer[...,1]*(r>f+.1)
    w=(.18+1.52*raw[...,9:11].sigmoid())*raw.new_tensor([8.,2.])*truth[...,None]
    A=b["camera"].float().clamp(-.8,.8)*w[...,None]
    B=b["previous"].float().clamp(-1.5,1.5)*w[...,None]
    u=b["insert"].float().clamp(-1.5,1.5)
    t=(right/(left+right).clamp_min(.001))[...,None]
    new=(u[...,0]*(1.-t)+u[...,1]*t)*w
    lam_c=(12.+1600.*raw[...,13].mean((1,2)).sigmoid())[:,None].expand(-1,6)
    lam_o=.48+10.*raw[...,11].mean(-1).sigmoid()*(1.-.70*role[...,2].mean(-1))
    lam_o=lam_o[...,None].expand(*lam_o.shape,B.shape[-1])
    lam_u=.28+6.*raw[...,12].sigmoid()*(1.-.70*role[...,3])
    # For a single observed layer compare its target to the current depth.
    z=b["render"][...,3].float()
    dz=torch.where(r>f+.1,r-f,f-z).clamp(-.55,.55)
    direction=torch.stack([dz,torch.zeros_like(dz)],-1)*w
    return kernels(A,B,new,direction,lam_c,lam_o,lam_u)


def bias(parts,mode):
    a,b=parts
    values=torch.stack([a,b,a+b],-3)
    diagonal=values.diagonal(dim1=-2,dim2=-1).clamp_min(0.)
    norms=(diagonal+.0001).rsqrt()
    correlation=values*norms[...,None,:]*norms[...,:,None]
    r=correlation.size(-1)
    correlation=correlation*(1.-eye(a,r))
    if mode=="scrambled":
        correlation=correlation.roll((17,17),(-2,-1))
    if mode=="detached":
        correlation=correlation.detach()
    if mode=="camera":
        correlation=correlation[:,:,:1].expand_as(correlation)
    if mode=="old":
        correlation=correlation[:,:,1:2].expand_as(correlation)
    if mode=="none":
        correlation=correlation*0.
    # Preserve the sign of the predicted interaction. Opposite heads may read
    # corroborating, incompatible, coupled or distant evidence.
    z=correlation.clamp(-1.,1.)
    fields=torch.stack([z,-z,z.abs(),-z.abs()],-3)
    return (4.5*fields).flatten(0,1).flatten(1,2).contiguous()


def relational_block(layer,h,weight,pool):
    n,L,d=h.shape
    q,k,v=layer.qkv(layer.norm(h)).reshape(n,L,3,layer.heads,-1).unbind(2)
    if pool:
        # Keep the pointwise gate and change only the support of its average.
        gated=(v*k.sigmoid()).transpose(1,2)
        y=v*q.sigmoid()+(weight.softmax(-1).to(v.dtype)@gated).transpose(1,2)
    else:
        y=F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                    attn_mask=weight.to(q.dtype)).transpose(1,2)
    h=h+layer.proj(y.reshape(n,L,d))
    return h+layer.ffn(h)


class Interdependence(Observed):
    def __init__(self,kind="joint",width=WIDTH):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__("pooled"if kind=="pooled"else "joint",width)
        self.kind=kind

    def forward(self,b,variant="live"):
        if set(b)!=set(MEASURE)or variant not in ("live","none","scrambled","camera","old","mute","uniform"):
            raise ValueError("expected only direct camera and optical measurements")
        a=b["correction"].float()
        links=b["links"].float()
        curve=b["curvature"].float().diagonal(dim1=-2,dim2=-1)
        frame=torch.cat([a,links,curve,a-links[:,:6]],-1).asinh()
        current=b["measurement"].float()
        f,p,n=current.shape[:3]
        x=physical(b)
        inputs=torch.cat([current,frame[:,None,None].expand(-1,p,n,-1)],-1)
        context=self.query(x,b["views"],variant=="uniform")
        features=self.read(torch.cat([x,context],-1).flatten(0,1))
        h=features+.77*self.measure(inputs.flatten(0,1))+self.positions.to(features.dtype)
        for block in self.layers[:3]:
            h=block(h)
        prior=self.first(h).float().reshape(f,p,n,-1)
        mode=self.kind if variant in ("live","mute","uniform")else variant
        with torch.autocast(device_type=h.device.type,enabled=False):
            if variant=="mute":
                msg=prior.new_zeros(f,p,n,28)
            else:
                msg=solve(prior,b,True)["message"]
            kernel=bias(evidence(prior,b),mode)
        h=h+.58*self.feedback(torch.cat([prior,msg],-1).flatten(0,1))
        for block in self.layers[3:]:
            h=relational_block(block,h,kernel,self.pool)
        updated=prior+self.refine(h).float().reshape(f,p,n,-1)
        with torch.autocast(device_type=h.device.type,enabled=False):
            answer=solve(updated,b,True)
        out=updated[...,:7]+self.final(torch.cat([updated,answer["message"]],-1)).float()
        return dict(layer=out[...,:3],cause=out[...,3:],prior=prior,updated=updated,**answer)
