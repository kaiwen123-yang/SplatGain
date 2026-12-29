"""Witness a second surface with other RGB-D cameras before asking to uncover it."""
import torch
from torch.nn import functional as F
from .v7_observe import render


def pixels(k,depth):
    h,w=depth.shape[-2:]
    y,x=torch.meshgrid(torch.arange(h,device=depth.device,dtype=depth.dtype),
                       torch.arange(w,device=depth.device,dtype=depth.dtype),indexing="ij")
    return torch.stack([(x-k[2])/k[0],(y-k[3])/k[1],x*0.+1.],-1).reshape(-1,3)


def cameras(T,maximum):
    o=T[:,:3,3]
    axis=T[:,:3,2]
    similarity=axis@axis.T
    baseline=torch.cdist(o,o)
    quality=(baseline/.08).clamp_max(1.)*similarity.clamp_min(0.)/(1.+baseline)
    quality.fill_diagonal_(-1.)
    return quality.argsort(descending=True,stable=True)[:,:min(maximum,len(T)-1)]


def warp(rays,depth,rgb,k,T,near,i,guide):
    """One depth-tested winner per destination pixel *and source camera*, never counting it twice."""
    h,w=depth.shape[-2:]
    N=h*w
    ids=near[i]
    n=len(ids)
    R=T[i,:3,:3]
    M=T[ids,:3,:3]
    t=T[ids,:3,3]-T[i,:3,3]
    z=depth[ids].reshape(n,N)
    vec=(rays[None]@(M.transpose(1,2)@R))*z[...,None]+(t@R)[:,None]
    u,v,D=vec.unbind(-1)
    x=(k[0]*u/D.clamp_min(.01)+k[2]).round().long()
    y=(k[1]*v/D.clamp_min(.01)+k[3]).round().long()
    legal=(D>.2)&(D<8)&(z>=.3)&(z<=8.)&(x>=0)&(x<w)&(y>=0)&(y<h)
    dest=(w*y+x).clamp(0,N-1)
    # Form the near and rear supports separately. The rear one may be occluded in frame i.
    surface=guide.reshape(-1)[dest]
    valid=legal&(surface>=.3)
    address=torch.arange(N,device=depth.device,dtype=torch.int64)[None].expand(n,-1)
    def reduce(mask):
        depth_code=(D.clamp(0,9)*100000.).round().long()
        missing=1000000*N
        code=torch.where(mask,depth_code*N+address,missing)
        grouped=code.new_full((n,N),missing)
        grouped.scatter_reduce_(1,dest,code,reduce="amin")
        return grouped
    back=reduce(valid&(D>surface+.10))
    front=reduce(valid&((D-surface).abs()<(.013+.005*D.square()).clamp_max(.06)))
    def values(q):
        ys=q%N
        valid=q<1000000*N
        color=rgb.view(len(rgb),N,3)[ids[:,None],ys].float()/255.
        return (q//N).float()/100000.,color,valid
    return values(front),values(back)


def consensus(raw):
    z,c,mask=raw
    def middle(x,m):
        return x.masked_fill(~m,float("nan")).nanmedian(0).values.nan_to_num()
    med=middle(z,mask)
    ok=mask&((z-med).abs()<(.015+.006*med.square()).clamp_max(.06))
    color=middle(c,ok[...,None])
    spread=(c-color).abs().mean(-1)
    disp=middle(spread,ok)
    count=ok.sum(0)
    return med,color,disp,count


def dilate(x,width):
    return F.max_pool2d(x[None,None],2*width+1,1,width)[0,0]


def classify(C,depth,guide,alpha,front,back):
    """Positive score denotes a credible rear explanation. Unknown is kept distinct."""
    h,w=depth.shape
    def image(a):
        return a.reshape(h,w)
    d,c,diff,seen=front
    z,bg,noise,views=back
    rgb=C.reshape(-1,3).float()/255.
    res=(rgb-bg).abs().mean(-1)
    error=(rgb-c).abs().mean(-1)
    back_ok=(views>=2)&(noise<.065)&(z>d+.1)
    mask=back_ok&(seen>=1)&(d>.2)&(z<8.)
    front_z=image(d)
    back_z=image(z)
    possible=image(mask)&(alpha>.5)
    # Relative radiometric contrast on independently observed far surface.
    e=image(res)
    maximum=dilate(e*possible,4)
    cliff=(maximum-e).clamp_min(0)
    separation=(e/(maximum+.018)).clamp(0,1)
    missing=dilate((depth<.3).float(),5)
    relief=(dilate(depth,7)-guide>.10).float()
    # Keep a local foreground vote even where the sensor reports depth on the wrong layer.
    ambiguity=possible&((missing>0)|(relief>0))
    known=ambiguity&(maximum>.07)
    colorpass=torch.sigmoid((.065+image(noise)*.3-e)/.018)
    adaptive=torch.sigmoid((.49-separation)/.12)
    agree=torch.sigmoid((image(error-diff)-e+.01)/.025)
    p=colorpass*(.68*adaptive+.32*agree)
    return torch.stack([front_z,back_z,image(seen),image(views),image(noise),e,image(error),maximum,
           possible.float(),known.float(),p,missing,relief,cliff],-1)


@torch.no_grad()
def observe(rgb,depth,k,T,g,maximum=12):
    assert len(depth)>=3 and rgb.shape==(*depth.shape,3)
    rays=pixels(k,depth)
    T=depth.new_tensor(T) if not torch.is_tensor(T) else T
    near=cameras(T,maximum)
    K=g.new_tensor([[k[0],0,k[2]+.5],[0,k[1],k[3]+.5],[0,0,1.]])
    inv=torch.linalg.inv(T)
    result=[]
    for i in range(len(depth)):
        img,a,_=render(g,inv[i:i+1],K,*depth.shape[-2:])
        a=a[0,:,:,0]
        z=depth[i]
        model=img[0,:,:,3]
        guide=torch.where((z>=.3)&((z-model<.10)|(a<.5)),z,model)
        f,b=warp(rays,depth,rgb,k,T,near,i,guide)
        evidence=classify(rgb[i],z,guide,a,consensus(f),consensus(b))
        result.append(evidence)
    return torch.stack(result)
