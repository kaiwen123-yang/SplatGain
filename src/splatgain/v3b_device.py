"""Host-visible RGB, depth moment and opacity without a CPU quaternion conversion."""
import numpy as np
import torch


@torch.no_grad()
def render_covariance(model, view):
    from gsplat import rasterization
    f=model.field
    K=torch.as_tensor(view.K,device='cuda',dtype=torch.float32).clone()[None]
    T=torch.as_tensor(np.linalg.inv(view.pose),device='cuda',dtype=torch.float32)[None]
    K[:,:2,2]+=.5
    h,w=view.size
    axes=f.orientation.cuda()*f.log_scale.cuda().exp()[:,None,:]
    cov=axes@axes.transpose(-1,-2)
    image,alpha,_=rasterization(f.center.cuda(),None,None,f.opacity_logit.cuda().sigmoid(),
                               f.rgb.cuda(),T,K,w,h,packed=False,eps2d=.09,near_plane=.05,
                               render_mode='RGB+D',backgrounds=K.new_full((1,3),.05),
                               covars=cov)
    return torch.cat((image[0],alpha[0]),-1).cpu().numpy()
