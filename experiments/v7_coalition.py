"""Two complementary admission orders, fixed-opacity-budget controls and actual map withdrawal."""
import json
import os
import sys
import numpy as np
import torch
from experiments.v7_map import ROOT,sha,queue,Seal,source,score,setup,read,emit,DEVICES
from experiments.v5_summary import verify_group
from splatgain.v7_barrier import replace_opacity,interpolate
from splatgain.v7_lock import opacity
from splatgain.v7_coalition import evaluate,policy

STAGE="credit"
ORDERS=("app","gate","open","mobile")
MODES=("origin","proposal","net","shuffled","forward","reverse","risk","soft","restore","consensus")
ARMS=tuple(name+"_"+kind for name in ORDERS for kind in MODES)


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    before=ROOT/"barrier"/m/"maps"/s
    meta={v["arm"]:v for v in json.loads((before/"sealed.json").read_text())}
    def get(name):
        p=before/(name+".sgx")
        assert sha(p)==meta[name]["field"]
        return p.read_bytes()
    collector=Seal(STAGE,s,m)
    c,z,k,T,_=source(s,m)
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    rows=[]
    for label in ORDERS:
        zero,target=get(label+"_origin"),get(label+"_proposal")
        a,b=opacity(zero),opacity(target)
        assert replace_opacity(zero,b)==target
        x=torch.tensor(a,device="cuda")
        y=torch.tensor(b,device="cuda")
        scores,stats=evaluate(zero,a,b,k,T,depth)
        assert stats["worst"]<=max(.05,stats["events"]*5.e-5)
        histogram=None
        for tag in MODES:
            if tag=="origin":
                op=a
            elif tag=="proposal":
                op=b
            else:
                limits=policy(scores,x,y,tag)
                op=interpolate(x,y,limits).cpu().numpy()
            payload=replace_opacity(zero,op)
            count=int((op!=a).sum())
            change=op.astype(int)-a
            volume=int(abs(change).sum())
            if tag=="net":
                histogram=np.bincount(change+255,minlength=511)
            if tag=="shuffled":
                assert np.array_equal(np.bincount(change+255,minlength=511),histogram)
            collector.put(label+"_"+tag,payload,edits=count,magnitude=volume,
                          source=meta[label+"_proposal"]["field"])
        rows.append(dict(scene=s,mode=m,group=label,**stats))
        print(s,m,label,stats["events"],stats["net"],stats["worst"])
    collector.finish(ARMS)
    emit.save("credit_audit_"+m+"_"+s,rows)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        verify_group(ROOT,"barrier",76)
        queue(STAGE,"v7_coalition",ARMS,workers=4)
        emit.save("credit_audit",[q for m in ("direct","prior")for s in DEVICES for q in read(
                   ROOT/"results"/("credit_audit_"+m+"_"+s+".csv"))])
