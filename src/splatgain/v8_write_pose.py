"""Turn a per-camera solver result into an actual camera that constructs 3D points."""
import torch
from torch.nn.functional import normalize


def pose_step(camera_to_world, correction):
    """Local left update on the inverse camera. [translation / .04, rotation / .02]."""
    if correction.shape != (len(camera_to_world), 6):
        raise ValueError("one motion per exposed camera required")
    v = correction[:, :3] * .04
    w = correction[:, 3:] * .02
    x,y,z = w.unbind(1)
    q = torch.zeros_like(x)
    skew = torch.stack([q,-z,y,z,q,-x,-y,x,q],1).view(-1,3,3)
    theta = w.norm(dim=-1)[:,None,None]/torch.pi
    rot = torch.eye(3,device=w.device,dtype=w.dtype) + torch.sinc(theta)*skew
    rot += .5 * torch.sinc(theta/2.).square()*(skew @ skew)
    result = camera_to_world.clone()
    R = camera_to_world[:,:3,:3] @ rot.transpose(1,2)
    result[:,:3,:3] = R
    result[:,:3,3] -= (R @ v[:,:,None]).squeeze(2)
    return result


def limited(twist):
    return torch.cat([p/p.norm(dim=1,keepdim=True).clamp_min(1.)for p in twist.split(3,1)],1)


def perturb(camera_to_world, seed=117):
    gen = torch.Generator(device=camera_to_world.device).manual_seed(seed)
    v,w = torch.randn((2,len(camera_to_world),3),device=camera_to_world.device,
                      dtype=camera_to_world.dtype,generator=gen).unbind(0)
    return pose_step(camera_to_world,.5*torch.cat([normalize(v,dim=1),normalize(w,dim=1)],1))


def relative(reference, proposal):
    difference = reference[:,:3,:3].transpose(1,2)@proposal[:,:3,:3]
    vec = torch.stack([difference[:,2,1]-difference[:,1,2],difference[:,0,2]-difference[:,2,0],
                       difference[:,1,0]-difference[:,0,1]],1)
    cos2 = difference.diagonal(dim1=1,dim2=2).sum(1)-1.
    angle = torch.atan2(vec.norm(dim=1),cos2)
    move = (reference[:,:3,3]-proposal[:,:3,3]).norm(dim=1)
    return (1.e3*move.square().mean().sqrt()).item(), (1.e3*angle.square().mean().sqrt()).item()


def collect(twists, cameras, count):
    """By construction, repeated camera appearances have identical twists."""
    labels = cameras[:,0].long()
    out = twists.new_zeros((count,6))
    n = torch.bincount(labels,minlength=count)
    out.index_add_(0,labels,twists)
    out = out/n.clamp_min(1)[:,None]
    return limited(out),int((n>0).sum())


def robust(r,j,cameras,count):
    """Fixed point-to-plane IRLS update, ignoring proposed births and old-point motion."""
    group = cameras[:,0]
    weight = 1./(1.+(r/1.5).square())
    jt = j.transpose(1,2)*weight[:,None]
    H = j.new_zeros((count,6,6)).index_add_(0,group,jt@j)
    g = j.new_zeros((count,6,1)).index_add_(0,group,jt@r[...,None])
    regular = 10.*torch.eye(6,dtype=j.dtype,device=j.device)
    return limited(torch.linalg.solve(H+regular,g).squeeze(2))
