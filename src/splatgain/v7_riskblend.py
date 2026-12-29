"""One scalar per corresponding pair of splats. Constrain early, supported and total absorption separately."""
import torch
from .v7_replenish import camera
from .v7_observe import render
from .v7_virtual_fit import capture
from .v7_barrier import replace_opacity
from .v5_wire import encode,decode


def coordinate_map(left,right):
    assert left.shape==right.shape and left.ndim==2 and left.shape[1]==14
    code=encode(torch.cat([left,right]).cpu().numpy())
    cloud=torch.tensor(decode(code),device=left.device)
    return code,cloud


def scale_peak(p,w,law):
    """Lower and upper envelope parameterizations for attenuation at fixed projected support."""
    if law=="linear":
        return w*p
    if law=="thick":
        # Endpoints at one must remain exact even if a complete ray saturates.
        return torch.where(w>=1.,p,-torch.expm1(w*torch.log1p(-p.clamp_max(.999))))
    if law=="binary":
        return (w>.5).float()*p
    raise ValueError(law)


def commit(code,cloud,x,law):
    assert cloud.shape==(len(x)*2,14)
    gate=(x>.5).float()if law=="binary"else x
    control=torch.cat([1.-gate,gate])
    selected=scale_peak(cloud[:,10],control,"linear"if law=="binary"else law)
    peaks=(selected*255.).round().byte().cpu().numpy()
    return replace_opacity(code,peaks)


def to_sparse(g,meta,addresses,cut,finish,cap):
    n=len(g)//2
    events,size=capture(g,meta,addresses,cap)
    ok=(size<=cap)&(size>0)
    row,j=(events[...,1]>0).nonzero(as_tuple=True)
    rows=events[row,j]
    col=rows[:,0].long()
    tau=-torch.log1p(-rows[:,1].clamp_max(.999))
    z=rows[:,2]
    coef=torch.stack([tau*(z<cut[row]),tau*(z<finish[row]),tau],1)
    sign=torch.where(col<n,-1.,1.)
    nominal=coef.new_zeros(len(addresses),3)
    nominal.index_add_(0,row,coef*(col<n)[:,None])
    upper=coef.new_zeros(len(addresses),3)
    upper.index_add_(0,row,coef*(col>=n)[:,None])
    return row.int(),(col%n).int(),(coef*sign[:,None]),nominal,upper,ok


def prepare(g,k,T,d,rgb,ev,net=None,cap=384,budget=3072):
    K,V=camera(k,T,g)
    h,w=d.shape[-2:]
    n=len(g)//2
    rows=[];cols=[];values=[];before=[];after=[];valid=[];modes=[]
    skip=0
    for j in range(0,len(d),3):
        sl=slice(j,j+3)
        left,alpha,_=render(g[:n],V[sl],K,h,w)
        right,beta,_=render(g[n:],V[sl],K,h,w)
        _,_,meta=render(g,V[sl],K,h,w)
        raw=d[sl]
        observed=(raw>=.3)&(raw<=8.)
        p=ev[sl].float()
        front,far=p[...,0],p[...,1]
        prob=p[...,10]
        rear=(p[...,9]>.5)&(far>front+.1)
        strict=rear&(p[...,3]>=3)&(p[...,2]>=2)&(p[...,4]<.032)&(prob>.72)
        close=rear&((front-raw).abs()<=.03)
        z1,z2=left[...,3],right[...,3]
        a,b=alpha[...,0],beta[...,0]
        reliable=observed&((z1-raw).abs()<.035)&(a>.67)
        doubtful=(z1-z2).abs().clamp_max(.35)
        partial=(a-b).abs()>.18
        x=torch.arange(h*w,device=g.device)
        idx=torch.arange(len(raw),device=g.device)[:,None]+j
        priority=(((x*1664525+idx*1013904223)&65535).float()/65536.).reshape_as(raw)
        weight=(.4+priority)*((rear.float()+.18*observed+.4*strict)*(.025+doubtful)+.12*partial)
        best,hits=weight.flatten(1).topk(budget,1)
        frame=(idx-j).expand_as(hits)
        loc=(hits+frame*h*w).flatten()
        def at(v):
            return v.flatten()[loc]
        use=at(rear)
        z=torch.where(use,at(front),at(raw))
        end=torch.where(use,at(far),at(raw))
        cut=z+.43*(end-z)
        # One interval around the near layer is used for both layer alternatives.
        top=torch.where(use,cut,end+.07)
        threshold=torch.where(use,cut,z-.07)
        row,col,val,lo,hi,legal=to_sparse(g,meta,loc,threshold,top,cap)
        rows.append(row+skip);cols.append(col);values.append(val)
        before.append(lo);after.append(hi);valid.append(legal)
        skip+=len(loc)
        camera=j+frame.flatten()
        measured=at(observed)
        learned=at(net[sl])if net is not None else z*0.-1.
        colour=rgb[sl].float()/255.
        e1=(left[...,:3]-colour).abs().mean(-1)
        e2=(right[...,:3]-colour).abs().mean(-1)
        modes.append(dict(rear=use,strict=at(strict),p=at(prob),seen=at(close),ok=at(reliable),
                 measured=measured,valid=use|measured,learned=learned,
                 improved=at(e1-e2),miss_a=at(a<.50),miss_b=at(b<.50),camera=camera))
    return dict(row=torch.cat(rows).long(),col=torch.cat(cols).long(),v=torch.cat(values),
                a=torch.cat(before),b=torch.cat(after),kept=torch.cat(valid),atoms=n,
                **{k:torch.cat([v[k]for v in modes])for k in modes[0]})


def targets(data,mode):
    a,b=data["a"],data["b"]
    opened=data["strict"]
    if mode=="cross":
        opened=opened&(~data["seen"]|(data["improved"]>.018))
    elif mode=="clear":
        opened=opened&~data["seen"]
    elif mode=="neural":
        # Require a positive vote on sampled sites. Never interpret an absent site as a vote.
        opened=opened&((data["learned"]>.25)|(data["learned"]<0))
    elif mode=="shift":
        opened=opened.view(-1,3072).roll(91,1).reshape(-1)&data["rear"]
    elif mode=="conflict":
        opened=data["rear"]&(data["p"]>.52)&(data["improved"]>-.015)
    elif mode!="strict":
        raise ValueError(mode)
    high=torch.maximum(a,b)
    low=torch.minimum(a,b)
    gate=data["valid"]&data["kept"]
    near=data["rear"]&~opened
    protect=near&((data["p"]<.35)|data["ok"]|data["seen"])
    weak=near&~protect
    # For an opening set an upper bound on early thickness. At a solid near
    # witness or on a single layer ask for enough mass before the back cut.
    upper=torch.maximum(low[:,0],low.new_full((len(low),),.065))
    lower=high[:,1].clamp_max(2.75)
    coverage=high[:,2].clamp_max(1.05)
    scale=torch.stack([torch.where(opened,1.35,torch.where(data["rear"],0.,.16)),
              torch.where(opened,0.,torch.where(protect,.72,torch.where(weak,.06,.35))),
              gate.float()*.85],-1)*gate[:,None]
    return torch.stack([upper,lower,coverage],1),scale,opened


def predict(data,x):
    return data["a"].index_add(0,data["row"],data["v"]*x[data["col"],None])


def solve(data,mode,steps=40,prior=.5):
    target,scale,opened=targets(data,mode)
    row,col,value=data["row"],data["col"],data["v"]
    x=target.new_full((data["atoms"],),prior)
    old=x.clone()
    norm=target.new_zeros(len(x))
    # Diagonal majorizer of V^T W V, using the absolute row sum for every residual.
    radius=target.new_zeros(target.shape).index_add_(0,row,value.abs())
    norm.index_add_(0,col,(value.abs()*(radius*scale)[row]).sum(-1))
    reg=.003+norm*.00015
    rate=.91/(norm+reg)
    sign=target.new_tensor([1.,-1.,-1.])
    def loss(z):
        err=(sign*(z-target)).relu()
        return (.5*scale*err.square()).sum()
    initial=float(loss(predict(data,x)))
    for t in range(steps):
        extra=(t/(t+3.))*(x-old)
        point=x+extra
        error=(sign*(predict(data,point)-target)).relu()
        g=(sign*scale*error)[row]
        grad=reg*(point-prior)
        grad.index_add_(0,col,(value*g).sum(-1))
        old,x=x,(point-rate*grad).clamp(0.,1.)
    final=float(loss(predict(data,x)))
    assert x.isfinite().all()and final<=initial+max(.01,.0005*initial)
    return x,int((opened&data["kept"]).sum()),initial,final
