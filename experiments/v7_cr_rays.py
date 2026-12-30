"""Same-sensor controls. Depth references are reserved for scoring and stratum assignment."""
import sys
from experiments.v7_cr_common import (inputs,init,draw,gpu,decode,map_bytes,batches,partitions,
        Counts,certify,save,collect,torch,np,WIDTH,HEIGHT)
from experiments.v7_prior_pose import measurements


def warp(z,rel,K):
    """Forward z-buffer in the integer-centred camera model. No target depth required."""
    h,w=z.shape[-2:]
    assert (h,w)==(HEIGHT,WIDTH)
    a=gpu(rel).reshape(-1,4,4)
    b=len(a)
    x=(torch.arange(w,device=z.device)-float(K[0,2]))/float(K[0,0])
    y=(torch.arange(h,device=z.device)-float(K[1,2]))/float(K[1,1])
    ray=torch.stack([x[None].expand(h,w),y[:,None].expand(h,w),torch.ones_like(z.reshape(b,h,w)[0])])
    d=z.reshape(b,1,-1).float()
    xyz=(a[:,:3,:3]@ray.reshape(3,-1))*d+a[:,:3,3:]
    u,v,depth=xyz.unbind(1)
    i=(u*float(K[0,0])/depth+float(K[0,2])).round().long()
    j=(v*float(K[1,1])/depth+float(K[1,2])).round().long()
    good=(d[:,0]>0)&(depth>.05)&(i>=0)&(i<w)&(j>=0)&(j<h)
    idx=torch.where(good,j*w+i,0)
    out=torch.full_like(depth,torch.inf)
    out.scatter_reduce_(1,idx,torch.where(good,depth,torch.inf),"amin")
    return torch.where(out.isfinite(),out,0.).reshape(z.shape)


def median(values,axis=1):
    q=values.masked_fill(values<=0,torch.nan).nanmedian(axis).values
    return torch.nan_to_num(q,nan=0.)


def surround(d):
    t=torch.nn.functional.pad(d,(1,1,1,1))
    return median(torch.stack([t[:,y:y+HEIGHT,x:x+WIDTH] for x in range(3)
                                for y in range(3) if (x,y)!=(1,1)],1))


@torch.inference_mode()
def analyze(n):
    init()
    r,_,_,_,_,_,_,_=inputs(n)
    K=r["K"]
    g=gpu(decode(map_bytes("lap"+str(n))))
    count=Counts(n)
    ids=r["order"][r["valid"]]
    assert np.isfinite(r["earlier"][r["valid"]]).all()
    reader=measurements(n,[i-q for i in ids for q in (1,4)])
    for ix,Q,d,lost in batches(r):
        ref,_=draw(g,Q,K,lost)
        bands=partitions(d,lost)
        stack=np.zeros((len(ix),2,HEIGHT,WIDTH),dtype="f")
        for j in np.flatnonzero(r["valid"][ix]):
            stack[j]=np.stack([next(reader),next(reader)])
        previous,earlier=gpu(stack).unbind(1)
        def compensated(name,z):
            T=np.where(r["valid"][ix,None,None],r[name][ix],Q)
            return warp(z,np.linalg.inv(Q)@T,K)
        one=compensated("previous",previous)
        four=compensated("earlier",earlier)
        both=(one>0)&(four>0)
        consistent=both&((one-four).abs()<=.05)
        bands.update(pair=(d>0)&consistent,conflict=(d>0)&both&~consistent,
                     no_pair=(d>0)&~both,observed1=(d>0)&(one>0),observed4=(d>0)&(four>0))
        for name,z in (("map",ref),("raw_one",previous.double().mul(1000).round()*.001),
                       ("warp_one",one),("warp_four",four),("pair_mean",(one+four)*.5*both),
                       ("spatial",surround(d))):
            count.add(name,z,d,ref,bands)
    assert next(reader,None)is None
    rows=count.rows()
    certify(n,rows)
    save("cr_rays_"+str(n),rows)


if __name__=="__main__":
    if sys.argv[1:]:
        analyze(int(sys.argv[1]))
    else:
        collect("cr_raw","v7_cr_rays",["cr_rays"])
