"""Use the precise SGX decoder and withdraw only edits touching actual failed writing rays."""
import os
import json
import sys
import numpy as np
import torch
from experiments.v7_map import ROOT,setup,source,Seal,read,sha,queue,score,DEVICES,emit
from experiments.v5_summary import verify_group
from splatgain.v7_lock import enforce,opacity
from splatgain.v7_barrier import replace_opacity

STAGE="locked"
TRACES=("app","gate","mobile","open")
KEYS=("ten","two")
ARMS=tuple(kind+"_"+mode for kind in TRACES for mode in KEYS)


def field(d,table,key):
    f=d/(key+".sgx")
    assert sha(f)==table[key]["field"]
    return f.read_bytes()


def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.125)
    c,z,k,T,g=source(s,m)
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    report=Seal(STAGE,s,m)
    logs=[]
    src=ROOT/"barrier"/m/"maps"/s
    table={t["arm"]:t for t in json.loads((src/"sealed.json").read_text())}
    for kind in TRACES:
        original=field(src,table,kind+"_origin")
        x=opacity(original)
        for mode in KEYS:
            name=kind+"_"+mode
            raw=field(src,table,name)
            revised,steps=enforce(original,raw,k,T,depth,mode)
            values=opacity(revised)
            y=opacity(raw)
            assert np.all((values==x)|(values==y)) and not any(steps[-1])
            changed=int((values!=x).sum())
            before=int((x!=y).sum())
            assert sum(t[-1]for t in steps)==before-changed
            assert replace_opacity(original,values)==revised
            report.put(name,revised,source=table[name]["field"],basis=table[kind+"_origin"]["field"],
                edited=changed,initial_edits=before,cycles=len(steps)-1)
            cols=("violations","origin_disagrees","final_disagrees","full_break","early_replays","no_change","reverted")
            for i,row in enumerate(steps):
                logs.append(dict(scene=s,mode=m,arm=name,iteration=i,initial_edits=before,final_edits=changed,
                   **dict(zip(cols,row))))
            print(s,m,name,before,changed,len(steps)-1,steps[0])
    report.finish(ARMS)
    emit.save(f"withdraw_{m}_{s}",logs)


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
        queue(STAGE,"v7_lock",ARMS,workers=4)
        emit.save("withdraw",[q for m in ("direct","prior")for s in DEVICES
                  for q in read(ROOT/"results"/f"withdraw_{m}_{s}.csv")])
