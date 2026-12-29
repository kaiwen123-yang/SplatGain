"""Matched foreground texture veto and geometry-interval study using frozen proposals."""
import os
import sys
import time
import torch
from experiments.v7_map import setup,source,queue,score,Seal,ROOT,sha
from experiments.v7_peel import PROBES,initial,load
from experiments.v7_patch import stored
from experiments.v5_summary import verify_group
from splatgain.v5_wire import decode
from splatgain.v7_reveal import geometry
from splatgain.v7_interval import fit

STAGE="interval"
STEPS=(16,48,144)
BRANCHES=("interval","veto","both","depth","cross","solid","precise","hard","scramble",
          "lock","fixedcross","surface","stable","plain")
ARMS=("input","strict","rgbd",*(a+"_"+str(j)for a in BRANCHES for j in STEPS))


def build(s,m):
    import json
    setup()
    torch.cuda.set_per_process_memory_fraction(.215)
    c,z,k,T,_=source(s,m)
    report=Seal(STAGE,s,m)
    raw,h=initial(s,m)
    g=torch.tensor(decode(raw),device="cuda")
    obs=load(s)
    features=stored(s,obs)
    rgb=torch.tensor(c,device="cuda").float()/255.
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    enriched=torch.cat([g,geometry(rgb,depth,k,T,obs)])
    d=ROOT/"reveal"/m/"maps"/s
    prior={x["arm"]:x for x in json.loads((d/"sealed.json").read_text())}
    for label in ("input","strict","rgbd"):
        a=label if label=="input"else label+"_144"
        p=d/(a+".sgx")
        assert sha(p)==prior[a]["field"]
        report.put(label,p.read_bytes(),source=h,loss=0.,active=0,attempts=0,seconds=0.)
    for kind in BRANCHES:
        field=g if kind=="plain" else enriched
        method="cross"if kind=="plain"else kind
        begin=time.monotonic()
        for j,val,loss,active,attempts in fit(field,len(g),rgb,depth,k,T,obs,features,method,STEPS):
            assert torch.isfinite(val).all()
            spent=time.monotonic()-begin
            report.put(kind+"_"+str(j),val,source=h,loss=loss,active=active,attempts=attempts,seconds=spent)
            print(s,kind,j,active,attempts,round(loss,5),round(spent,2),torch.cuda.max_memory_allocated())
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
        for tag,n in (("tracking_support",6),("reveal",12)):
            verify_group(ROOT,tag,n)
        queue(STAGE,"v7_interval",ARMS,scenes=PROBES,modes=("direct",),workers=3)
