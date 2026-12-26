"""Independent per-anchor radiance estimates tied to measured depth, never the reverse."""
import torch
from .v3y_read import consensus


def fuse(layers,cost,default_z,default_rgb):
    """Each layer is premultiplied explicitly before this call then divided by mass.
    Columns are straight RGB, color alpha, z, foreground alpha. Color-only proxies
    contribute to RGB but cannot vote in the geometric median.
    """
    if layers.ndim!=4 or layers.shape[-1]!=6 or layers.shape[0]!=9:
        raise ValueError("nine compatible source images required")
    color,mass,z,alpha = layers[...,:3],layers[...,3],layers[...,4],layers[...,5]
    depth = consensus(z,alpha,cost,default_z)
    distance = (z-depth[None])/(.07+.012*depth[None])
    pose = torch.exp(-.5*(cost-cost.min())/.35**2)[:,None,None]
    # Geometric disagreement reduces foreground confidence only. The independent
    # proxy in the unseen color channel retains a vote proportional to its mass.
    probability = torch.where(depth[None]>0.,1./(1.+distance.square()),1.)
    weight = pose*((mass-alpha).clamp_min(0.)+alpha*probability)
    total = weight.sum(0)
    value = (weight[...,None]*color).sum(0)/total[...,None].clamp_min(1.e-6)
    rgb = torch.where((total>=.1)[...,None],value,default_rgb)
    return rgb.clamp(0.,1.),depth
