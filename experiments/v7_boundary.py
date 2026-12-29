"""Does finer independent support actually recover the old ambiguous profiles?"""
import os
import sys
import json
import torch
from experiments.v7_map import setup,score,queue,Seal,source,ROOT,sha
from experiments.v7_trace import SCENES
from splatgain.v5_wire import decode
from splatgain.v7_boundary import propose,fit

STAGE="boundary"
STEPS=(24,96,192)
TESTS=(("coarse","balanced"),("fine","balanced"),("split","balanced"),
       ("split","rigid"),("split","mean"),("split","appearance"),("analytic","balanced"))
ARMS=("original","refill","split","analytic",*(s+"_"+a+str(i)for s,a in TESTS for i in STEPS))


def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.185)
    c,z,k,T,g=source(s,m)
    report=Seal(STAGE,s,m)
    d=ROOT/"layered"/m/"maps"/s
    item,=[q for q in json.loads((d/"sealed.json").read_text())if q["arm"]=="joint_11"]
    f=d/"joint_11.sgx"
    assert sha(f)==item["field"]
    base=torch.tensor(decode(f.read_bytes()),device="cuda")
    analytic=torch.tensor(g,device="cuda")
    extra,cut=propose(c,z,k,T,base)
    fields={"coarse":base,"fine":torch.cat([base,extra]),
            "split":torch.cat([cut,extra]),"analytic":torch.cat([analytic,extra])}
    for name,arm in zip(("original","refill","split","analytic"),fields):
        report.put(name,f.read_bytes()if arm=="coarse" else fields[arm],fit=0.,detail=len(extra) if arm!="coarse"else 0)
    for arm,kind in TESTS:
        for i,val,loss in fit(fields[arm],c,z,k,T,kind,STEPS):
            report.put(arm+"_"+kind+str(i),val,fit=loss,detail=len(extra) if arm!="coarse"else 0)
            print(s,arm,kind,i,round(loss,5))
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
        queue(STAGE,"v7_boundary",ARMS,scenes=SCENES,modes=("direct",),workers=4)
