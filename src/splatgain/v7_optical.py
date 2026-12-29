"""Layer-focused refinement. Writes use neither held-out masks nor evaluation poses."""
import numpy as np
import torch
from .v7_observe import render
from .v7_refit import weights,objective
from .v7_layers import layer_score


def material(g,u,kind):
    delta=u.tanh()
    fine=kind in ("locked","nudge")
    radius=g[:,7:10].amax(1,keepdim=True).clamp(.0005,.040)
    extent=torch.minimum(radius*.55,radius.new_tensor(.005)) if fine else radius*.85
    pos=g[:,:3]+extent*delta[:,:3]
    sigma=g[:,7:10]*torch.exp((.48 if fine else 1.20)*delta[:,3:6])
    color=(g[:,11:]+.24*delta[:,7:10]).clamp(0,1)
    gain=g[:,10:11]
    peak=(gain+(1.25 if fine else 2.25)*gain*(1.-gain)*delta[:,6:7]).clamp(0,.999)
    return torch.cat([pos,g[:,3:7],sigma,peak,color],1)


def adjust(g,c,z,k,T,kind,save_at):
    rgb=g.new_tensor(np.ascontiguousarray(c))
    rgb/=255.
    depth=g.new_tensor(z.astype("f")/5000.)
    V=torch.linalg.inv(g.new_tensor(T))
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    u=torch.zeros((len(g),10),device=g.device,requires_grad=True)
    optim=torch.optim.Adam([u],lr=.065,fused=True)
    steps=max(save_at)
    rng=np.random.default_rng(321)
    idx=np.concatenate([rng.permutation(len(T))for _ in range(1+steps*3//len(T))])[:steps*3]
    order=torch.tensor(idx.reshape(-1,3),device=g.device)
    results=[]
    core,edge,front,back,text=weights(rgb,depth)
    for j,views in enumerate(order):
        optim.zero_grad(set_to_none=True)
        f=material(g,u,kind)
        I,a,meta=render(f,V[views],K,depth.size(-2),depth.size(-1))
        D=depth[views];C=rgb[views]
        image=objective(I,a,C,D,"contrast")
        if kind=="mean":
            optical=image*0.
        else:
            sharp=.0 if kind in ("hit","nudge","color") else 1.6 if kind=="hard"else .55
            coupling=.0 if kind=="hit"else .4
            valid=core[views]
            scale=.025 if kind in ("hit","color","nudge")else .065
            attention=valid+.12*(1-valid)
            if kind not in ("plain","hit","color"):
                attention=attention*(1+2.*edge[views]+text[views])
            loss=layer_score(meta,f[:,11:],D,C,attention/attention.sum().clamp_min(1.),
                             coupling=coupling,sharp=sharp)
            optical=scale*loss
        total=image+optical+.001*u.square().mean()
        total.backward()
        torch.nn.utils.clip_grad_norm_([u],.15,error_if_nonfinite=True)
        if j==int(steps*.75):
            optim.param_groups[0]["lr"]=.022
        optim.step()
        if j+1 in save_at:
            result=material(g,u.detach(),kind)
            results.append((j+1,result,float(total.detach())))
    return results
