"""Direct and protected starts on the original real segments, with no new query-derived features."""
import os
import sys
import json
import time
import torch
from experiments.v7_map import ROOT,queue,score,Seal,setup,sha
from experiments.v7_route import restore as load,STORE
from experiments.v7_inner import ACTORS,colors
from experiments.v7_owner import restore,verify
from experiments.v5_summary import verify_group
from splatgain.v7_route import evaluate
from splatgain.v7_write import revise
from splatgain.v7_barrier import basis,interval,replace_opacity

STAGE="route_eval"
ACTUAL=tuple(k+"_11"for k in ACTORS)
LOCKED=tuple(k+"_locked"for k in ("joint","pooled","outer","local"))
FLAGS=("norigid","noold","nonew","noactor","roll")
SWITCH=("fixed","mute","permute","nocross")
ARMS=("protected","enriched","analytic",*ACTUAL,*LOCKED,*FLAGS,*SWITCH,"care","strong","sharp",
     "subset","untinted","origin","proposed","coverage","ten")


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.23)
    out=Seal(STAGE,s,m)
    g,f,pack,ev,rgb,d,k,T=load(s,m)
    q=ROOT/"products"/m/"maps"/s
    raw=q/"protected.sgx"
    covered=json.loads((STORE/m/s/"seal.json").read_text())
    assert sha(raw)==covered["initial"]
    def put(name,item,h="none",counts=None,tiles=0,estimate=0.):
        stats=(0,0,0,0)if counts is None else list(map(int,counts))
        result=out.put(name,item,model=h,tiles=tiles,eligible=stats[1],shrink=stats[2],open=stats[0],
                       preserve=stats[3],inference=estimate,source=covered["packet"])
        print(s,m,name,len(result),stats,flush=True)
        return result
    put("protected",raw.read_bytes())
    put("enriched",f)
    def update(tag,record,model,flag="live",profile="main",elapsed=0.):
        field,counters=revise(f,ev,record,rgb,d,k,T,profile=profile,variant=flag)
        final=colors(field,g,k,T,d,rgb)
        put(tag,final,model,counters,record["stats"].size(1)//256,elapsed)
        return final
    assert "teacher"not in pack and "target"not in pack
    for actor in ACTORS:
        net,h=restore(actor,11)
        torch.cuda.synchronize()
        start=time.monotonic()
        result=evaluate(net,pack)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
        final=update(actor+"_11",result,h,elapsed=elapsed)
        if actor+"_locked"in LOCKED:
            update(actor+"_locked",result,h,"locked")
        if actor=="joint":
            update("analytic",result,"none","analytic")
            for flag in FLAGS:
                update(flag,result,h,flag)
            for flag in SWITCH:
                other=evaluate(net,pack,flag)
                update(flag,other,h)
                del other
            for p in ("care","strong","sharp"):
                update(p,result,h,profile=p)
            update("subset",evaluate(net,pack,tiles=2),h)
            uncolored,n=revise(f,ev,result,rgb,d,k,T)
            put("untinted",uncolored,h,n,result["stats"].size(1)//256)
            # Compare measurements on exactly the same union geometry. The baseline remains protected.
            code,a,b,_=basis(g.cpu().numpy(),final.cpu().numpy())
            put("origin",replace_opacity(code,a))
            put("proposed",replace_opacity(code,b),h)
            for flag,(alpha,stats)in interval(code,a,b,k,T,d,modes=("coverage","ten")).items():
                put(flag,replace_opacity(code,alpha),h)
        del net,result,final
    out.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"route",38)
        for k in ACTORS:
            verify(k,11)
        queue(STAGE,"v7_route_eval",ARMS,workers=3)
