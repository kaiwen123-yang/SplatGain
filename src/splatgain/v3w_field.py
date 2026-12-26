"""A persistent, source-addressed field built in chronological batches on one GPU."""
import torch
import torch.nn.functional as F
from .v3w_dense import packet, solve_packet, points


def admission(indices, stride):
    """One phase-shifted location per grid cell, selected independently of the policy."""
    if stride not in (1,2,3,4,5,6,8):
        raise ValueError("invalid lattice spacing")
    r = torch.arange(0,120,stride,device=indices.device)
    c = torch.arange(0,160,stride,device=indices.device)
    t = indices[:,None,None]
    y = r[None,:,None] + ((t//stride+c[None,None,:]//stride)%stride)
    x = c[None,None,:] + ((t+r[None,:,None]//stride)%stride)
    ok = (x<160) & (y<120)
    return ((y*160+x).flatten(1).clamp_max(19199)),ok.flatten(1)


def orient(normal):
    """Quaternion in wxyz order. Tangential scales are equal, so sign is immaterial."""
    n = torch.where(normal[...,2:] < 0., -normal, normal)
    return F.normalize(torch.stack([1+n[...,2],-n[...,1],n[...,0],torch.zeros_like(n[...,0])],-1),dim=-1)


def encode(root, indices, stride, net=None, *, camera=True, simple=False):
    p = packet(root,indices)
    y = solve_packet(p,net,camera=camera)
    out = points(p,y,simple=simple)
    index,slots = admission(indices,stride)
    b = torch.arange(len(index),device=index.device)[:,None]
    z = p["q"][b,index,2].clamp_min(.1)
    scale = out["width"][b,index]*z*stride / torch.sqrt(root.K[0,0]*root.K[1,1])
    gaussian = torch.cat((out["center"][b,index], orient(out["normal"][b,index]),
                         torch.stack([scale,scale,scale*out["axial"][b,index]],-1),
                         out["alpha"][b,index,None],out["rgb"][b,index]),-1)
    keep = slots & out["valid"][b,index]
    ids = indices[:,None]*19200+index
    return dict(gaussian=gaussian,keep=keep,uid=ids,prior=out["ids"],
                shift=out["change"],share=out["share"],twist=out["twist"],
                precision=y["precision"],mass=y["mass"])


def deposit(packet, state, nrows, *, index=None):
    """Write normal increments to referenced old measurements with nonnegative support.

    The index argument optionally maps global source ids to the small training
    submap. Absent sources do not become row zero.
    """
    ids = packet["prior"]
    vote = packet["share"]
    values = torch.cat([packet["shift"], torch.ones_like(packet["shift"][...,:1])],-1)
    if index is not None:
        ids = index[ids]
        vote = vote*(ids>=0)
        ids = ids.clamp_min(0)
    if state is None:
        state = values.new_zeros((nrows,4))
    # Sum the source increments before normalizing. The anchor has unit mass.
    for m in range(ids.shape[-1]):
        delta = values*vote[:,:,m,None]
        state.index_add_(0,ids[:,:,m].reshape(-1),delta.reshape(-1,4))
    return state


def update(g, address, support):
    v = support[address]
    # Smooth cap at 2.5 cm on the total historical displacement.
    change = v[...,:3]/(1+v[...,3:])
    shift = change * torch.rsqrt(1.+change.square().sum(-1,keepdim=True)/.025**2)
    return torch.cat((g[...,:3]+shift,g[...,3:]),-1)


def make(root, net=None, *, stride=3, camera=True, simple=False, feedback=True, batch=8):
    frames = len(root.T)
    device = root.T.device
    evidence = None
    blocks = []
    stats = []
    for start in range(0,frames,batch):
        idx = torch.arange(start,min(start+batch,frames),device=device)
        result = encode(root,idx,stride,net,camera=camera,simple=simple)
        if feedback and not simple:
            evidence = deposit(result,evidence,frames*19200)
        keep = result["keep"]
        blocks.append((result["gaussian"],result["uid"],keep))
        stats.append(torch.cat([result["twist"],keep.sum(1,keepdim=True),
                                result["mass"].sum(1,keepdim=True),result["precision"].sum(1,keepdim=True)],1))
    values,address,keep = (torch.cat(entries) for entries in zip(*blocks,strict=True))
    if evidence is not None:
        values = update(values,address,evidence)
    return values[keep].contiguous(), torch.cat(stats)


def readout(g, T, K, width, height):
    import gsplat
    intrinsic = K.clone()
    intrinsic[:2,2] += .5
    views = torch.linalg.inv(T).reshape(-1,4,4)
    img,alpha,_ = gsplat.rasterization(g[:,:3].contiguous(), g[:,3:7].contiguous(),
            g[:,7:10].contiguous(), g[:,10].contiguous(), g[:,11:14].contiguous(),
            views,intrinsic[None].expand(len(views),-1,-1).contiguous(),
            width,height,packed=False,eps2d=.09,near_plane=.05,render_mode="RGB+ED",
            backgrounds=K.new_full((len(views),3),.05))
    return img[...,:3],img[...,3],alpha[...,0]
