"""Matched offline refinement ablations. These operations count toward any deployment cost."""
import os
import sys
import json
import torch
from experiments.v7_map import setup,queue,source,score,ROOT,Seal,sha
from splatgain.v5_wire import decode
from splatgain.v7_refit import adjust

STAGE="optics"
SCENES=("vista","vista_new","vista_b3","office","1_desk","cables_1","lap3")
TRIALS=(("fine","rgb"),("fine","basic"),("fine","all"),("fine","free"),("fine","static"),
        ("fine","contrast"),("full","free"),("free","free"))
ARMS=("baseline",*(a+"_"+k+"_"+str(j)for a,k in TRIALS for j in (12,48)))


def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    c,z,k,T,_=source(s,m)
    d=ROOT/"junction"/m/"maps"/s
    table={q["arm"]:q["field"]for q in json.loads((d/"sealed.json").read_text())}
    report=Seal(STAGE,s,m)
    for a,kind in TRIALS:
        f=d/(a+".sgx")
        assert sha(f)==table[a]
        g=torch.tensor(decode(f.read_bytes()),device="cuda")
        if (a,kind)==TRIALS[0]:
            report.put("baseline",f.read_bytes(),source=table[a],loss=0.)
        for j,value,loss in adjust(g,c,z,k,T,kind,48,(12,48)):
            assert torch.isfinite(value).all()
            if kind=="rgb":
                assert torch.equal(value[:,:11],g[:,:11])
            report.put(a+"_"+kind+"_"+str(j),value,source=table[a],loss=loss)
        print(s,a,kind)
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
        queue(STAGE,"v7_optics",ARMS,scenes=SCENES,modes=("direct",),workers=5)
