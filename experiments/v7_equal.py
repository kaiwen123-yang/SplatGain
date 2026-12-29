"""Freeze every legal edit and the count of each type. Only its learned ranking can vary."""
import os
import sys
import torch
from experiments.v7_map import ROOT,source,score,queue,setup,Seal
from experiments.v7_anchor import restore as anchor
from experiments.v7_material import restore as material
from experiments.v7_neighbors import load
from experiments.v7_layered import SEEDS,MIX
from splatgain.v5_layers import multiply
from splatgain.v7_marginal import accumulate,score as utility

STAGE="equal"
ARMS=("decline","random","geometry",*(f"{name}_{k}_{j}"for name in ("B","D")for k in MIX for j in SEEDS))


def reduce(b,prob,eligible):
    addr=b["id"].flatten()
    mass=b["main"].flatten()*eligible.flatten()
    z=prob.new_zeros(len(b["g"]))
    return z.index_add(0,addr,mass*prob.flatten())/z.index_add(0,addr,mass).clamp_min(1.e-6)


def bank(b):
    g=b["g"]
    n=len(g)
    a=b["angle"]*.5
    z=a*0.
    rot=multiply(b["rot"][:,None],torch.stack([a.cos(),z,z,a.sin()],-1))
    spread=b["scale"].clamp_min(.0001)[...,None]*g.new_tensor([.85,1.6,.28])
    p=b["point"]
    in_map=((p>=g[:,:3].amin(0))&(p<=g[:,:3].amax(0))).all(2)
    support=b["confirm"].sum(-1)
    free=b["through"].sum(-1)
    clear=b["conflict"].sum(-1)
    birth=b["legal"]&(support>=1)&(clear<=support)&in_map
    match=b["match"]&(free>=1)
    old=reduce(b,torch.ones_like(a),match)>.5
    old&=(g[:,10]>.13)
    extra=torch.cat([p,rot,spread,torch.full_like(z[...,None],96./255.),b["rgb"]],-1)[birth]
    frame=torch.arange(len(birth),device=g.device,dtype=torch.int32)[:,None].expand_as(birth)[birth]
    owner=torch.cat([frame.new_full((n,),-1),frame])
    f=torch.cat([g,extra])
    opacity=f[:,10].clone()
    opacity[:n][old]-=16./255.
    return old,birth,match,owner,f,opacity


def choose(mask,scores,number):
    eligible=mask.nonzero().flatten()
    rank=scores[eligible].argsort(descending=True,stable=True)
    return eligible[rank[:number]]


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.145)
    out=Seal(STAGE,s,m)
    b,_=load(s,m,"real")
    c,z,k,T,_=source(s,m)
    old,birth,match,owner,f,op=bank(b)
    n=len(b["g"])
    stats=accumulate(f,op,owner,n,c,z,k,T)
    gain,harm=utility(stats)
    # An edit must touch another measured ray. No access to queried pixels or labels.
    viable=stats[:,16]>.025
    old&=viable[:n]
    novel=viable[n:]
    old_n=int(old.sum())//4
    new_n=int(novel.sum())//4
    assert min(old_n,new_n)>0,(s,old_n,new_n)
    metric=gain/(gain+harm+.005)
    expected=None
    def put(a,old_score,new_score,h):
        nonlocal expected
        i=choose(old,old_score,old_n)
        j=choose(novel,new_score,new_n)+n
        g=torch.cat([f[:n],f[j]])
        g[i,10]=op[i]
        if a=="decline":
            g[:n,10]=f[:n,10]
            g[n:,10]=0.
        values=out.put(a,g,model=h,old=old_n,new=new_n,options_old=int(old.sum()),options_new=int(novel.sum()))
        if expected is None:
            expected=values
        else:
            import numpy as np
            assert np.array_equal(expected[:n,:10],values[:n,:10])
            assert np.array_equal(expected[:n,11:],values[:n,11:])
            delta=np.rint((expected[:n,10]-values[:n,10])*255.)
            assert int((delta==16).sum())==old_n and int((values[n:,10]>0).sum())==new_n
            assert np.all(np.rint(values[n:,10]*255.)==96)
        print(a,s,m,old_n,new_n)
    put("decline",metric[:n],metric[n:],"none")
    torch.manual_seed(733)
    rand=torch.rand_like(metric)
    put("random",rand[:n],rand[n:],"none")
    put("geometry",metric[:n],metric[n:],"none")
    for name,restore in (("B",anchor),("D",material)):
        for j in SEEDS:
            for family in MIX:
                net,h=restore(family,j)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    result=net(b,"live",write=False)
                p=result["raw"][...,:4].softmax(-1)
                prior=reduce(b,p[...,2],match)
                put(f"{name}_{family}_{j}",prior,p[...,3][birth],h)
                del net,result
    out.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        name,s,m=sys.argv[1:]
        if name=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        queue(STAGE,"v7_equal",ARMS)
