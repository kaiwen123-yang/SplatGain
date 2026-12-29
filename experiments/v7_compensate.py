"""Re-evaluate jointly committed old and new splats on two disjoint groups of RGB-D measurements."""
import json
import os
import sys
import torch
from experiments.v7_map import ROOT,setup,score,source,queue,sha,Seal
from experiments.v7_partition import PROBES
from experiments.v7_visits import split
from experiments.v5_summary import verify_group
from splatgain.v7_barrier import replace_opacity
from splatgain.v5_wire import decode
from splatgain.v7_compensate import evaluate,decide

STAGE="compensation"
ORIGINS=("gate_reference","gate_stable","prior_stable")
METHODS=("reference","merged","two","consistent","reliable","exact","soft","raise_only","lower_only","fill","shuffle")
ARMS=tuple(k+"_"+v for k in ORIGINS for v in METHODS)


def previous(s,m):
    folder=ROOT/"reconfirm"/m/"maps"/s
    entries={r["arm"]:r for r in json.loads((folder/"sealed.json").read_text())}
    for k in ORIGINS:
        p=folder/(k+".sgx")
        assert sha(p)==entries[k]["field"]
        yield k,p.read_bytes(),entries[k]["field"]


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.075)
    out=Seal(STAGE,s,m)
    c,z,k,T,_=source(s,m)
    d=torch.tensor(z.astype("f")/5000.,device="cuda")
    rgb=torch.tensor(c,device=d.device).contiguous()
    groups=split(s,len(T))
    for name,raw,h in previous(s,m):
        g=torch.tensor(decode(raw),device=d.device)
        base=(g[:,10]*255.).round().byte()
        options,stats=evaluate(g,k,T,d,rgb,groups)
        actions=decide(base,options,stats)
        assert tuple(actions)==METHODS
        for a,x in actions.items():
            code=replace_opacity(raw,x.cpu().numpy())
            less=int((x<base).sum());more=int((x>base).sum())
            out.put(name+"_"+a,code,origin=h,less=less,more=more,amount=int(x.long().sum()))
            print(name,a,less,more,flush=True)
    out.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        assert s in PROBES
        if task=="build":
            build(s,m)
        else:
            assert task=="score"
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"reconfirm",36)
        queue(STAGE,"v7_compensate",ARMS,scenes=PROBES,workers=2)
