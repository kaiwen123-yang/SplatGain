"""Constrain joint opacity edits on fixed decoded fields and audit the exact stock renderer."""
import json
import os
import sys
import torch
import numpy as np
from experiments.v7_map import ROOT,setup,source,Seal,queue,score,sha,emit,read,DEVICES
from experiments.v5_summary import verify_group
from splatgain.v7_barrier import interval,replace_opacity,basis,compare
from splatgain.v5_wire import decode

STAGE="barrier"
TARGETS={"app":("products","protected"),"gate":("decision","joint_11"),
         "mobile":("visible","joint_11"),"open":("decision","open"),"native":("visible","raw")}
TESTS=("origin","proposal","coverage","ten","two")
ARMS=tuple(f"{name}_{k}"for name in TARGETS for k in TESTS)
COUNTERS=("touched","protected","opacity_conflict","depth_conflict")
CHECKS=("lost_all","lost_valid","lost_ten","lost_two","added_all","added_valid","added_ten","added_two","base")


def previous(s,m,stage,a):
    folder=ROOT/stage/m/"maps"/s
    rec,=[r for r in json.loads((folder/"sealed.json").read_text())if r["arm"]==a]
    f=folder/(a+".sgx")
    assert sha(f)==rec["field"]
    return decode(f.read_bytes()),rec["field"]


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.135)
    collector=Seal(STAGE,s,m)
    c,z,k,T,g=source(s,m)
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    observations=[]
    for label,(stage,a)in TARGETS.items():
        proposed,digest=previous(s,m,stage,a)
        u,x,y,moved=basis(g,proposed)
        results=interval(u,x,y,k,T,depth)
        values=dict(origin=x,proposal=y,**{name:item[0]for name,item in results.items()})
        assert all(np.all((v>=np.minimum(x,y))&(v<=np.maximum(x,y)))for v in values.values())
        # Nested feasibility constraints should never permit a larger change.
        def size(n):
            return np.abs(values[n].astype("i")-x)
        for lo,hi in zip(TESTS[1:-1],TESTS[2:]):
            assert np.all(size(lo)>=size(hi))
        direct=compare(u,x,{key:v for key,v in values.items()if key!="origin"},k,T,depth)
        counts=direct["proposal"][-1]
        for key,v in values.items():
            name=f"{label}_{key}"
            code=replace_opacity(u,v)
            c0=collector.put(name,code,start_n=len(g),split=int(moved.sum()),source=digest)
            assert np.array_equal(np.rint(c0[:,10]*255.).astype("u1"),v)
            change=int(size(key).sum())
            output=dict(scene=s,mode=m,arm=name,changed=int((x!=v).sum()),byte_magnitude=change,
                    **dict(zip(COUNTERS,results[key][1]if key in results else [0]*4)),
                    **dict(zip(CHECKS,direct[key]if key!="origin"else [0]*8+[counts])))
            observations.append(output)
            print(s,m,name,output["lost_all"],output["lost_valid"],output["lost_ten"],output["lost_two"])
    collector.finish(ARMS)
    emit.save(f"barrier_checks_{m}_{s}",observations)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        for previous_name in ("products","decision","visible"):
            verify_group(ROOT,previous_name,76)
        queue(STAGE,"v7_barrier",ARMS,workers=4)
        emit.save("barrier_checks",[q for m in ("direct","prior")for s in DEVICES
                 for q in read(ROOT/"results"/f"barrier_checks_{m}_{s}.csv")])
