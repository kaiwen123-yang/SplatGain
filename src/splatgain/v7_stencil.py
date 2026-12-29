"""One-sided attenuation in standardized coordinates of a 3D Gaussian.

Only a single mean, orientation, density and covariance are exported per atom.
The projected attenuation formula treats the projection Jacobian as fixed.
"""
import torch

GRID=(.125,.45,1.5,5.,16.)
LEVELS=(0.,-.375,.375,-.75,.75,-1.25,1.25,-2.,2.)


def axes(g):
    """Return R diag(s) with column axes. SGX stores w,x,y,z quaternions."""
    w,x,y,z=torch.nn.functional.normalize(g[:,3:7],dim=-1).unbind(-1)
    r=torch.stack([1.-2.*(y*y+z*z),2.*(x*y-w*z),2.*(x*z+w*y),
                   2.*(x*y+w*z),1.-2.*(x*x+z*z),2.*(y*z-w*x),
                   2.*(x*z-w*y),2.*(y*z+w*x),1.-2.*(x*x+y*y)],-1).view(-1,3,3)
    return r*g[:,None,7:10]


def alter(g,axis,strength,bias):
    if axis.shape!=strength.shape or strength.shape!=bias.shape or strength.shape!=(len(g),):
        raise ValueError("one coordinate and quadratic per atom required")
    if (strength<0.).any()or (axis<0).any()or (axis>2).any():
        raise ValueError("invalid axis or negative precision")
    ids=torch.arange(len(g),device=g.device)
    direction=axes(g)[ids,:,axis.long()]
    k=1.+2.*strength
    out=g.clone()
    out[:,:3]-=(2.*strength*bias/k)[:,None]*direction
    out[ids,axis.long()+7]*=k.rsqrt()
    out[:,10]*=(-strength*bias.square()/k).exp()
    return out


def projection(A,conic):
    """A is the 2x3 projected square root, conic is the original 2x2 inverse."""
    slope=A.transpose(-2,-1)@conic
    variance=1.-(slope*A.transpose(-2,-1)).sum(-1)
    return slope,variance


def footprint(field,V,K,conics):
    # gsplat only needs the first-order Jacobian for the local affine approximation.
    p=field[:,:3]@V[:,:3,:3].transpose(1,2)+V[:,None,:3,3]
    x,y,z=p.unbind(-1)
    invz=1./z.clamp_min(.05)
    a=V[:,:3,:3][:,None]@axes(field)[None]
    mx=a[...,0,:]-(x*invz)[...,None]*a[...,2,:]
    my=a[...,1,:]-(y*invz)[...,None]*a[...,2,:]
    M=torch.stack([mx*(K[0,0]*invz)[...,None],my*(K[1,1]*invz)[...,None]],-2)
    f,t,e=conics.unbind(-1)
    C=torch.stack([f,t,t,e],-1).view(*f.shape,2,2)
    slope,var=projection(M,C)
    # Cropped frustum derivatives may differ from the local pinhole derivative.
    # Do not extrapolate negative conditional variance.
    good=torch.isfinite(slope).all(-1)&torch.isfinite(var)&(var>-.002)&(var<=1.002)
    slope=torch.where(good[...,None],slope,0.)
    var=torch.where(good,var.clamp(0.,1.),1.)
    return torch.cat([slope,var[...,None]],-1).contiguous()


def polynomial(raw,variance,grid=GRID):
    """Coefficients of the improvement, evaluated from sufficient statistics.

    raw contains sum w m^p for p=0..4 and sum w t m^p for p=0..2.
    t is the desired log attenuation of an individual projected sample.
    """
    k=variance.new_tensor(grid)
    d=k/(1.+2.*k*variance[...,None])
    x=d.square()
    h0,h1,h2,h3,h4,r0,r1,r2=(q[...,None]for q in raw.unbind(-1))
    return torch.stack([2.*d*r2-x*h4,4.*d*r1-4.*x*h3,2.*d*r0-6.*x*h2,-4.*x*h1,-x*h0],-1)


def choose(coefficients,ridge=.035,centered=False):
    """Among rank-one candidates and no change, maximize benefit on all measured supports."""
    if coefficients.ndim!=4 or coefficients.shape[1:]!=(3,len(GRID),5):
        raise ValueError("invalid gain coefficients")
    sb=coefficients.new_tensor(LEVELS[:1]if centered else LEVELS)
    grid=coefficients.new_tensor(GRID)
    z=coefficients@torch.stack([sb**p for p in range(5)])
    penalty=(1.+2.*grid).log()[:,None].square()+2.*(grid[:,None]*sb.square()/(1.+2.*grid[:,None])).square()
    z=z-ridge*(penalty+.025)
    gain,index=z.flatten(1).max(1)
    axis=index//(len(sb)*len(grid))
    level=grid[(index//len(sb))%len(grid)]
    bias=sb[index%len(sb)]
    return axis,level*(gain>0.),bias,gain.clamp_min(0.)
