"""Reopen fixed learned fields and compare layer-aware fits at the same iteration counts."""
import os
import sys
import json
import torch
from experiments.v7_map import setup,queue,source,score,ROOT,Seal,sha
from splatgain.v5_wire import decode
from splatgain.v7_optical import adjust

STAGE="depthfit"
SCENES=("vista","vista_new","vista_b3","office","1_desk","1_room","cables_1","lap3")
KINDS=("mean","hit","color","plain","coupled","hard","locked","nudge")
STEPS=(16,64)
ARMS=("baseline",*(k+str(j)for k in KINDS for j in STEPS))


def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    c,z,k,T,_=source(s,m)
    d=ROOT/"layered"/m/"maps"/s
    r,=[r for r in json.loads((d/"sealed.json").read_text()) if r["arm"]=="joint_11"]
    report=Seal(STAGE,s,m)
    f=d/"joint_11.sgx"
    assert sha(f)==r["field"]
    g=torch.tensor(decode(f.read_bytes()),device="cuda")
    report.put("baseline",f.read_bytes(),source=r["field"],loss=0.)
    for kind in KINDS:
        for j,value,loss in adjust(g,c,z,k,T,kind,STEPS):
            assert torch.isfinite(value).all()
            report.put(kind+str(j),value,source=r["field"],loss=loss)
        print(s,kind)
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
        queue(STAGE,"v7_depthfit",ARMS,scenes=SCENES,modes=("direct",),workers=5)
