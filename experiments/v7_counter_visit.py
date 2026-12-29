"""Actual N transfers from the same 18 exposures. Compare the same slots with no edits and two permutations."""
import os
import sys
import json
from unittest.mock import patch
import numpy as np
import torch
from experiments.v7_neighborhood import SCENES,load,selection,split,inputs
from experiments.v7_map import ROOT,MODES,Seal,queue,score,source,setup,emit
from experiments.v7_counter_field import predict,restore,commit,audit,decode,opacity
from experiments.v7_counter_visit_check import ARMS,ACTORS,stage
from experiments.v5_summary import verify_group
from splatgain.v7_revisit import collect,decide,apply
from splatgain.v7_other_views import policies
from splatgain.v7_countercommit import rearrange
from splatgain.v7_barrier import interval,replace_opacity


@torch.inference_mode()
def build(s,m,j):
    setup()
    torch.cuda.set_per_process_memory_fraction(.138)
    c,z,k,T,points=source(s,m)
    initial,upper,anchor,*_=inputs(s,m,len(points))
    fold=split(s,len(T))
    sel=selection(fold)
    extra=np.ones(len(T),dtype=bool)
    extra[sel]=False
    b,q=load(s,m)
    g=torch.tensor(decode(initial),device="cuda")
    n=len(g)
    assert q["slots"]==n and len(T)==q["writes"]and q["selected"]==len(sel)==18
    d=torch.tensor(z.astype("f")/5000.,device=g.device)
    rgb=torch.tensor(np.ascontiguousarray(c),device=g.device)
    h,w=d.shape[-2:]
    out=Seal(stage(j),s,m)
    def put(name,code,model="none",start=None):
        lower=raised=born=amount=0
        if start is not None:
            delta=opacity(code).astype(int)-start
            lower=int((delta[:n]<0).sum())
            raised=int((delta[:n]>0).sum())
            born=int((delta[n:]>0).sum())
            amount=int(np.abs(delta).sum())
        out.put(name,code,model=model,selected=len(sel),writes=len(T),source=q["sensor"],
                lower=lower,raised=raised,born=born,amount=amount)
    put("anchor",anchor)
    put("initial",initial)
    put("upper",upper)
    for kind in ACTORS:
        net,hsh=restore(kind,j)
        decision=predict(net,b,"live")
        del net
        raw=commit(initial,g,b,decision,k,T[sel],h,w,controls=True)
        audit(raw,n)
        start=opacity(raw["empty"])
        x=torch.tensor(start,device=d.device)
        y=torch.tensor(opacity(raw["flex"]),device=d.device)
        other=raw["empty"]
        first=collect(other,x,y,k,T[sel],d[sel],rgb[sel],fold[sel])
        test=decide(first,x,y,n)["safe"]
        safe=apply(other,x,y,test)
        del first
        result=collect(other,x,y,k,T[extra],d[extra],rgb[extra],fold[extra])
        second=policies(result,x,y,torch.tensor(opacity(safe),device=d.device),n)
        candidate=apply(other,x,y,second["lower_guard"])
        pending=opacity(candidate)
        envelope=replace_opacity(other,np.maximum(start,pending))
        clamp=interval(envelope,start,pending,k,T,d,modes=("ten",),batch=4)
        bounded=replace_opacity(other,clamp["ten"][0])
        raw.update(safe=safe,guard=bounded,guard_roll=rearrange(other,bounded,n))
        for name,code in raw.items():
            put(kind+"_"+name,code,hsh,start)
        print(s,m,j,kind,torch.cuda.max_memory_allocated(),flush=True)
        del result,second,decision
    out.finish(ARMS)


def evaluate(s,m,j):
    # Extend the standard reader only by paired counters from the exact same depths.
    from experiments import v5_score
    names=("compact",*ARMS)
    index=0
    original=v5_score.score_batch
    reference={}
    def paired(cloud,ctx,cnn,baseline):
        nonlocal index
        name=names[index%len(names)]
        assert (baseline is None)==(name=="compact")
        index+=1
        stats,state,image,z=original(cloud,ctx,cnn,baseline)
        valid=ctx[4]
        known=(z>0.)&valid
        diff=z-ctx[3]
        good=known&(diff.abs()<=.10)
        front=known&(diff<-.10)
        lost=valid&~known
        if name=="compact":
            reference.clear()
        if name=="compact"or name.endswith("_empty"):
            reference["self"]=(good,front,lost)
        if name in ("anchor","compact"):
            reference["anchor"]=(good,front,lost)
        for base,(before,near,missing)in reference.items():
            for k,mask in (("harm",before&~good),("fix",good&~before),("near",front&~near),("clear",near&~front),
                           ("miss",lost&~missing),("fill",missing&~lost),("edge",before&~good&ctx[5])):
                stats[base+"_"+k]=mask.sum()
        return stats,state,image,z
    with patch.object(v5_score,"score_batch",paired):
        score(stage(j),s,m,ARMS)
    assert index%len(names)==0 and index>0


def summaries(j):
    rows=[]
    for m in MODES:
        for s in SCENES:
            p=ROOT/stage(j)/m/"maps"/s/"sealed.json"
            saved=json.loads(p.read_text())
            assert [r["arm"]for r in saved]==list(ARMS)
            for q in saved:
                rows.append(dict(mode=m,**{k:q[k]for k in ("scene","arm","selected","writes","lower","raised","born","amount")}))
    return rows


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    j=int(sys.argv[1])
    key=stage(j)
    if len(sys.argv)>2:
        op,s,m=sys.argv[2:]
        assert s in SCENES and m in MODES and op in ("build","score")
        (build if op=="build"else evaluate)(s,m,j)
    else:
        verify_group(ROOT,"all_neighbors",10)
        verify_group(ROOT,f"countervalue_{j}",len(ACTORS))
        queue(key,"v7_counter_visit",ARMS,scenes=SCENES,workers=3,arguments=(str(j),))
        emit.save(key+"_changes",summaries(j))
