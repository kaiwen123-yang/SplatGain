"""Paired renewal and an explicit coverage guard. Only admit fixed trajectories."""
import json
import hashlib
import os
import sys
import torch
import numpy as np
from experiments.v7_map import ROOT,setup,source,read,score,Seal,queue,sha,PRIVATE
from experiments.v5_summary import verify_group
from experiments.v7_barrier import previous,TARGETS
from experiments.v7_trace import SCENES
from splatgain.v7_barrier import basis,replace_opacity,interval
from splatgain.v7_coalition import evaluate
from splatgain.v7_coupled import partners,select

STAGE="paired"
PROBES=SCENES+("1_desk","1_room",*PRIVATE)
GROUPS=("app","gate","open","mobile")
OPTIONS={"pair":("pair",{}),"add":("pair",dict(keep_additions=True)),
         "bounded":("margin",dict(keep_additions=True,exposure=True)),
         "joint":("soft",dict(keep_additions=True,exposure=True)),
         "mix":("soft",dict(keep_additions=True)),
         "floor":("soft",dict(keep_additions=True,exposure=True,floor=.65)),
         "no_move":("noshift",{}),"agree":("consensus",dict(keep_additions=True)),
         "risk":("reduction",dict(keep_additions=True))}
ARMS=tuple(g+"_"+k for g in GROUPS for k in ("initial","proposal",*OPTIONS,"protected"))


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    c,z,k,T,g=source(s,m)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    origin=ROOT/"barrier"/m/"maps"/s
    records={t["arm"]:t for t in json.loads((origin/"sealed.json").read_text())}
    out=Seal(STAGE,s,m)
    for label in GROUPS:
        target,h=previous(s,m,*TARGETS[label])
        code,a,b,moved=basis(g,target)
        before=replace_opacity(code,a)
        after=replace_opacity(code,b)
        assert all(hashlib.sha256(buf).hexdigest()==records[label+"_"+tag]["field"] for buf,tag in
                   ((before,"origin"),(after,"proposal")))
        x=torch.tensor(a,device="cuda")
        y=torch.tensor(b,device="cuda")
        pairs=partners(x,y,torch.tensor(moved,device="cuda"))
        credits,meta=evaluate(code,a,b,k,T,d)
        assert meta["worst"]<=max(.05,meta["events"]*5.e-5)
        def put(key,v):
            count=int(np.count_nonzero(v!=a))
            changed=int(abs(v.astype("i")-a).sum())
            out.put(label+"_"+key,replace_opacity(code,v),edits=count,magnitude=changed,source=h,pairs=len(pairs[0]))
            print(s,m,label,key,len(pairs[0]),count)
        put("initial",a)
        put("proposal",b)
        for key,(method,opts)in OPTIONS.items():
            values=select(x,y,pairs,credits,method,**opts).cpu().numpy()
            put(key,values)
            if key=="joint":
                maximum=replace_opacity(code,np.maximum(a,values))
                protected=interval(maximum,a,values,k,T,d,modes=("coverage",))["coverage"][0]
                put("protected",protected)
    out.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if len(sys.argv)>1:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"credit",76)
        queue(STAGE,"v7_coupled",ARMS,scenes=PROBES,workers=3)
