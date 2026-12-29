"""Evaluate responsibility and action value on exactly the same writer-side choices."""
import json
import os
import sys
import numpy as np
import torch
from experiments.v7_equal import bank,reduce,choose
from experiments.v7_map import ROOT,setup,source,Seal,queue,score,sha
from experiments.v7_value import point,restore
from experiments.v7_offers import load
from experiments.v7_protect import BASE
from experiments.v7_layered import SEEDS
from experiments.v5_summary import verify_group
from splatgain.v7_marginal import accumulate
from splatgain.v5_wire import decode

STAGE="priced"
CONTROLS=("decline","random","geometry","smooth","cause","residual","amount","permute",
           "fixed","mute","uniform","shuffled_11","unlabelled_11")
ARMS=CONTROLS+tuple("point_"+str(j)for j in SEEDS)+BASE


def rank(b,match,birth,h):
    return reduce(b,h[...,0],match),h[...,1][birth]


def extra(out,name):
    if name=="cause":
        return out["raw"][...,:4].softmax(-1)[...,2:]
    if name=="amount":
        cost=out["value"].clamp(0.,6.).sinh()/3.
        return cost[...,0]-cost[...,1]
    if name=="residual":
        return (out["quality"]-out["analytic"]).sigmoid()
    if name=="smooth":
        return out["analytic"].sigmoid()
    return out["quality"].sigmoid()


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    report=Seal(STAGE,s,m)
    b,_=load(s,m)
    assert "teach" not in b and "target" not in b
    c,z,k,T,_=source(s,m)
    old,birth,match,owner,f,op=bank(b)
    n=len(b["g"])
    stats=accumulate(f,op,owner,n,c,z,k,T)
    old&=stats[:n,16]>.025
    novel=stats[n:,16]>.025
    # The q-mask in the supervision cache is not permitted to change any legal choice.
    prior=ROOT/"equal"/m/"maps"/s
    records={t["arm"]:t for t in json.loads((prior/"sealed.json").read_text())}
    base=records["decline"]
    a,bn=int(old.sum()),int(novel.sum())
    assert (a,bn)==(base["options_old"],base["options_new"]),(s,m,a,bn)
    count,number=base["old"],base["new"]
    assert (count,number)==(a//4,bn//4)
    dormant=prior/"decline.sgx"
    assert sha(dormant)==base["field"]
    reference=decode(dormant.read_bytes())
    def put(label,h,ratings=None):
        if ratings is not None:
            i=choose(old,ratings[0],count)
            j=choose(novel,ratings[1],number)+n
            assert ratings[0].isfinite().all()and ratings[1].isfinite().all()
            g=torch.cat([f[:n],f[j]])
            g[i,10]=op[i]
        else:
            p=prior/(label+".sgx")
            assert sha(p)==records[label]["field"]
            g=p.read_bytes()
        actual=report.put(label,g,model=h,options_old=a,options_new=bn,old=count,new=number)
        assert np.array_equal(actual[:n,:10],reference[:n,:10])
        assert np.array_equal(actual[:n,11:],reference[:n,11:])
        if label!="decline":
            diff=np.rint((reference[:n,10]-actual[:n,10])*255.)
            assert (diff==16).sum()==count and np.isin(diff,[0,16]).all()
            assert np.all(np.rint(actual[n:,10]*255.)==96)
        print(s,m,label,count,number)
    put("decline","none")
    put("random","none")
    put("geometry","none")
    # Test the decision heads against the frozen geometry intervention, irrespective of real-valued map heads.
    for j in SEEDS:
        net,h=point(j)
        put("point_"+str(j),h,rank(b,match,birth,extra(net(b),"quality")))
        del net
    for label in BASE+("shuffled_11","unlabelled_11"):
        k,j=label.split("_")
        net,h=restore(k,int(j))
        def infer(flag):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                return net(b,flag,write=False)
        out=infer("live")
        put(label,h,rank(b,match,birth,extra(out,"quality")))
        if label=="joint_11":
            for tag in ("cause","smooth","amount","residual"):
                put(tag,h,rank(b,match,birth,extra(out,tag)))
            for flag in ("fixed","mute","permute","uniform"):
                q=infer(flag)
                put(flag,h,rank(b,match,birth,extra(q,"quality")))
                del q
        del net,out
    report.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        for group,num in (("value",26),("small",3),("equal",76)):
            verify_group(ROOT,group,num)
        queue(STAGE,"v7_priced",ARMS)
