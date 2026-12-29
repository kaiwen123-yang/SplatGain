"""Re-evaluate a bounded change in the deployed gate field under both true traversals."""
import sys
import os
import json
import torch
import numpy as np
from experiments.v7_map import ROOT,setup,score,source,Seal,queue,sha
from experiments.v7_partition import PROBES
from experiments.v7_visits import split
from experiments.v5_summary import verify_group
from splatgain.v7_revisit import target,collect,decide,apply
from splatgain.v7_lock import opacity
from splatgain.v7_barrier import replace_opacity
from splatgain.v7_arbitrate import protected

STAGE="revisit_check"
ARMS=("initial","upper","anchor","down","up","both","pooled","agreement","supported","robust","safe","only_fix",
      "focus","old","clean","weak","front","light","swapped","barrier")


def inputs(s,m,n):
    def frozen(stage,name):
        folder=ROOT/stage/m/"maps"/s
        rec,=[q for q in json.loads((folder/"sealed.json").read_text())if q["arm"]==name]
        p=folder/(name+".sgx")
        assert sha(p)==rec["field"]
        return p.read_bytes()
    a=frozen("compensation","gate_reference_reference")
    b=frozen("compensation","gate_stable_raise_only")
    old=frozen("products","protected")
    assert replace_opacity(a,opacity(b))==b
    x,y=opacity(a),opacity(b)
    trial=target(x,y,opacity(old),n)
    return a,b,old,x,trial


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.087)
    c,z,k,T,g=source(s,m)
    n=len(g)
    a,b,base,u,v=inputs(s,m,n)
    out=Seal(STAGE,s,m)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device=d.device).contiguous()
    x=torch.tensor(u,device=d.device)
    y=torch.tensor(v,device=d.device)
    stats=collect(a,x,y,k,T,d,rgb,split(s,len(T)))
    methods=decide(stats,x,y,n)
    def put(name,code):
        if name!="anchor":
            peaks=opacity(code)
            assert replace_opacity(a,peaks)==code
            delta=peaks.astype(int)-u
        else:
            delta=np.zeros(1,dtype=int)
        out.put(name,code,old=n,less=int((delta<0).sum()),more=int((delta>0).sum()),
                volume=int(np.abs(delta).sum()),net=int(delta.sum()))
    put("initial",a)
    put("upper",b)
    put("anchor",base)
    for label,flags in methods.items():
        put(label,apply(a,x,y,flags))
    mask=opacity(apply(a,x,y,methods["safe"]))
    put("barrier",protected(a,u,mask,k,T,d))
    out.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        label,s,m=sys.argv[1:]
        assert s in PROBES and label in ("build","score")
        if label=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"compensation",36)
        queue(STAGE,"v7_revisit",ARMS,scenes=PROBES,workers=2)
