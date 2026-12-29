"""Transfer one unchanged development recipe to the real 18-exposure windows of the revisit study."""
import os
import sys
import json
from unittest.mock import patch
import torch
from experiments.v7_map import ROOT,MODES,emit,Seal,queue,source,setup,sha
from experiments.v7_neighborhood import SCENES,split,selection
from experiments.v7_counter_panel import evaluate,original
from experiments.v7_return_quality_check import STAGE,ARMS,START
from experiments.v5_summary import verify_group
from experiments.v7_finish_field import focus,replace
from splatgain.v5_wire import encode,decode
from splatgain.v7_gap_cap import cap
from splatgain.v7_deposit import assign,proposed
from splatgain.v7_fused import observe
from splatgain.v7_sculpt import collect,estimate,apply,requests
from splatgain.v7_moments import change
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_supported_fit import fit


def readout(s,m,name):
    d=ROOT/"neighbors_route_11"/m/"maps"/s
    t,=[q for q in json.loads((d/"sealed.json").read_text())if q["arm"]==name]
    path=d/(name+".sgx")
    assert sha(path)==t["field"]
    return path.read_bytes()


@torch.no_grad()
def window(s,m):
    c,z,k,T,_=source(s,m)
    choice=selection(split(s,len(T)))
    initial=readout(s,m,"initial")
    old=torch.tensor(decode(initial),device="cuda")
    depth=torch.tensor(z.astype("f")/5000.,device=old.device)
    rgb=torch.tensor(c,device=old.device).contiguous()
    # Select the same 18 update cameras, while retaining the full neighbor search.
    info,aux=observe(rgb,depth,k,T,old,batch=3,compact=True)
    del aux
    return depth[choice],rgb[choice],k,T[choice],info[choice].float(),len(T)


@torch.no_grad()
def open_and_cover(g,d,c,k,T,ev):
    def repeat(q):
        return d.new_tensor(decode(encode(q.cpu().numpy())))
    condition=requests(ev,d)
    x=g
    for j in range(8):
        stats=collect(x,k,T,condition)
        if not j:
            first=stats[:,35]
        x=apply(x,estimate(stats),1. if not j else .8)
    opened=repeat(x)
    active=(torch.maximum(first,stats[:,35])<=.015).float()
    boosted=repeat(change(x,active,2,"two"))
    additions=proposed(assign(boosted,d,c,k,T,ev),"joint")
    full=repeat(torch.cat([boosted,additions]))
    limits,_=cap(full,len(boosted),k,T,ev)
    # Use the exact same packed field for the constrained and unconstrained peaks.
    raw=encode(torch.cat([boosted,additions]).cpu().numpy())
    fitted=replace_opacity(raw,limits["tight"])
    return opened,d.new_tensor(decode(fitted)),len(additions)


def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.152)
    d,c,k,T,ev,total=window(s,m)
    out=Seal(STAGE,s,m)
    for name in ("anchor","initial"):
        out.put(name,readout(s,m,name),writes=total,selected=len(d),new=0)
    for name,donor in START.items():
        code=readout(s,m,donor)
        out.put(name+"_empty",code,writes=total,selected=len(d),new=0)
        g=d.new_tensor(decode(code))
        opened,tight,extra=open_and_cover(g,d,c,k,T,ev)
        if name=="joint":
            out.put(name+"_open",opened,writes=total,selected=len(d),new=0)
            out.put(name+"_tight",tight,writes=total,selected=len(d),new=extra)
        with torch.enable_grad():
            # Keep the same 48-step schedule as the development trace. Stop at step 24.
            train=fit(tight,g,c.float()/255.,d,k,T,ev,(24,48),preserve=True)
            step,adjusted,loss=next(train)
            assert step==24
            train.close()
        code=encode(adjusted.cpu().numpy())
        if name=="joint":
            out.put(name+"_fitted",code,writes=total,selected=len(d),new=extra)
        with torch.no_grad():
            y=d.new_tensor(decode(code))
            interior,_=focus(y,k,T,ev)
            result=replace(code,change(y,interior,2,"two"))
        out.put(name+"_finish",result,writes=total,selected=len(d),new=extra)
        print(s,m,name,extra,round(loss,5),torch.cuda.max_memory_allocated(),flush=True)
    out.finish(ARMS)


def rows():
    return [dict(mode=m,**{key:q[key]for key in ("scene","arm","writes","selected","points","new")})
            for m in MODES for s in SCENES
            for q in json.loads((ROOT/STAGE/m/"maps"/s/"sealed.json").read_text())]


if __name__=="__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    if len(sys.argv)>1:
        op,s,m=sys.argv[1:]
        assert op in ("build","score")and s in SCENES and m in MODES
        if op=="build":
            build(s,m)
        else:
            with patch.multiple(original,ARMS=ARMS,stage=lambda j:STAGE):
                evaluate(s,m,11)
    else:
        verify_group(ROOT,"neighbors_route_11",20)
        verify_group(ROOT,"finish_field",16)
        queue(STAGE,"v7_return_quality",ARMS,scenes=SCENES,workers=2)
        emit.save(STAGE+"_counts",rows())
