"""Accumulate source resolution evidence through actual front-to-back transmittance."""
from hashlib import sha256
import numpy as np
import torch
from splatgain.v3x_compact import DTYPE, HEADER, unpack


def encode(raw,values,columns):
    """Maintain the input bounding box. Never re-quantize untouched channels."""
    x=np.asarray(values)
    if not np.isfinite(x).all() or x.shape!=unpack(raw).shape:
        raise ValueError("invalid edits")
    packet=bytearray(raw[:-32])
    d=np.frombuffer(packet,dtype=DTYPE,offset=HEADER.size)
    if "rgb" in columns:
        d["rgb"]=np.rint(255*x[:,11:].clip(0.,1.))
    if "opacity" in columns:
        d["alpha"]=np.rint(255*x[:,10].clip(0.,1.))
    if "width" in columns:
        d["s"]=x[:,[7,9]]
    if "position" in columns:
        lo,hi=np.array(HEADER.unpack_from(raw)[2:]).reshape(2,3)
        d["p"]=np.rint(((x[:,:3]-lo)/np.where(hi>lo,hi-lo,1)).clip(0,1)*65535)
    out=bytes(packet)+sha256(packet).digest()
    assert len(out)==len(raw)
    unpack(out)
    return out


def camera_batch(K,T):
    camera=torch.as_tensor(K,device=T.device,dtype=T.dtype).clone()
    camera[:2,2]+=.5
    return camera[None].repeat(len(T),1,1),torch.linalg.inv(T).contiguous()


def evidence(g,c,z,K,T,regions):
    """Weighted least squares diagonal majorizer for colors, plus finite depth conflicts.

    Two extra constant features per mask carry support and signed depth discrepancy.
    Differentiating a dot product gives the exact transpose over the forward visibility.
    """
    import gsplat
    camera,V=camera_batch(K,T)
    H,W=z.shape[1:]
    n=len(regions)
    aux=torch.zeros(len(g),6*n,device=g.device,requires_grad=True)
    colors=torch.cat((g[:,11:].contiguous(),aux),1)
    val,a,_=gsplat.rasterization(*(g[:,s].contiguous() for s in
           (slice(0,3),slice(3,7),slice(7,10),10)),colors,V,camera,W,H,
           packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED")
    with torch.no_grad():
        zz=val[...,-1]
        delta=z-zz
        residual=c-(val[...,:3]+.05*(1-a))
        valid=(z>=.3)&(z<=8.)&(a[...,0]>.45)
        w=valid.float()/(1.+(delta/.055)**2)
        params=[]
        for mask in regions:
            wt=w*mask
            params.extend([residual*wt[...,None],wt[...,None],
                       (valid*mask*delta.clamp(-.08,.08))[...,None],(valid*mask)[...,None]])
        src=torch.cat(params,-1)
    grad,=torch.autograd.grad(val[...,3:-1],aux,src)
    return grad.reshape(len(g),n,6)


def masks(c,z):
    def variation(x):
        return torch.maximum((x-torch.roll(x,1,1)).abs(),(x-torch.roll(x,1,2)).abs())
    e=variation(z).clamp(max=.25)*2+variation(c.mean(-1))
    e[:,0,:]=e[:,:,0]=0
    flat=e.flatten(1)
    # A fixed count of measurements in both partial-gradient controls.
    n=flat.shape[1]//8
    ids=flat.topk(n,dim=1).indices
    edge=torch.zeros_like(flat).scatter_(1,ids,1.)
    even=torch.zeros_like(flat)
    even[:,3:8*n:8]=1.
    return [torch.ones_like(z),edge.reshape_as(z),even.reshape_as(z)]


def propose(raw,rgb,depth,K,poses):
    g=torch.tensor(unpack(raw),device="cuda")
    count=torch.zeros(len(g),3,6,device=g.device)
    direction=torch.zeros(len(g),3,device=g.device)
    # View-averaged sightline is used only for the depth displacement control.
    for i in range(0,len(poses),4):
        span=slice(i,i+4)
        c=torch.as_tensor(rgb[span],device=g.device).float()/255.
        z=torch.as_tensor(depth[span],device=g.device).float()
        t=torch.as_tensor(poses[span],device=g.device).float()
        stat=evidence(g,c,z,K,t,masks(c,z))
        count+=stat
        direction+=stat[:,0,5:6]*(g[:,:3]-t[:,:3,3].mean(0))
    colors=[]
    for q in count.unbind(1):
        new=g.clone()
        new[:,11:]+=.92*q[:,:3]/(q[:,3:4]+1.)
        colors.append(encode(raw,new.cpu().numpy(),["rgb"]))
    move=g.clone()
    displacement=(count[:,0,4]/(count[:,0,5]+4)).clamp(-.02,.02)
    move[:,:3]+=.65*torch.nn.functional.normalize(direction)*displacement[:,None]
    updated=move.cpu().numpy()
    geometry=encode(raw,updated,["position"])
    both=encode(colors[0],updated,["position"])
    return dict(color=colors[0],edge=colors[1],uniform=colors[2],move=geometry,both=both)
