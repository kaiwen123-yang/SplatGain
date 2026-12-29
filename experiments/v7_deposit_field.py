"""Occupy only feasible gaps at fixed evidence. Preserve a same-geometry inactive control."""
import hashlib
import torch
from experiments.v7_moment_field import (sealed,setup,sensors,load,evidence,emit,SCENES,Collector,Seal,decode,encode)
from experiments.v7_field_runner import location,launch
from experiments.v7_deposit_grid import STAGE,BASES,METHODS,ARMS
from splatgain.v7_deposit import assign,proposed
from splatgain.v7_rgb import correct
from splatgain.v7_lock import opacity
from splatgain.v7_barrier import replace_opacity


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.135)
    d,rgb,k,T,origin,base,candidate=sensors(s)
    ev=load(s)if s in SCENES else evidence(s)[0]
    out=Seal(STAGE,s,"direct")if s in SCENES else Collector(location(STAGE,s),s,hashlib.sha256(candidate).hexdigest())
    out.put("protected",base)
    rows=[]
    for name in BASES:
        raw=sealed(s,"sculpt_field",name)
        out.put(name,raw)
        g=d.new_tensor(decode(raw))
        request=assign(g,d,rgb,k,T,ev)
        info={key:int(value.sum())for key,value in request["flags"].items()}
        def write(key,code):
            arm=name+"__"+key
            out.put(arm,code)
            x=opacity(code)
            assert (x[:len(g)]==opacity(raw)).all()
            rows.append(dict(scene=s,arm=arm,source=name,old=len(g),new=len(x)-len(g),active=int((x[len(g):]>0).sum()),
                    candidates=len(request["g"]),sha=hashlib.sha256(code).hexdigest(),**info))
        for method in METHODS:
            add=proposed(request,method)
            v=torch.cat([g,add])
            code=encode(v.cpu().numpy())
            write(method,code)
            if method=="joint":
                x=opacity(code)
                x[len(g):]=0
                write("empty",replace_opacity(code,x))
                for _ in range(2):
                    v[:,11:]=(v[:,11:]+.8*correct(v,g,k,T,(d,rgb),step=1)).clamp(0,1)
                write("tint",encode(v.cpu().numpy()))
        print(s,name,len(g),info,torch.cuda.max_memory_allocated(),flush=True)
    out.finish(ARMS)
    labels={t["arm"]:t for t in rows}
    emit.save(STAGE+"_edits_"+s,[labels[k]for k in ARMS if k in labels])


if __name__=="__main__":
    launch("v7_deposit_field",STAGE,ARMS,build,"sculpt_field")
