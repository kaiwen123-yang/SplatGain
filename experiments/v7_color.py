"""Compare appearance at exactly matched bytes for each of the 17 geometry bytes per row."""
import json
import os
import sys
import numpy as np
import torch
from experiments.v7_map import setup,queue,source,score,ROOT,Seal,sha,read
from experiments.v5_color import recolor
from splatgain.v5_wire import decode
from splatgain.v7_color import neighbours,refit,rgb_delta

STAGE="colors"
ARMS=("same","near","mix","sensor","robust","joint","prior","insert","shaded","newonly","sparse","bounded")


def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    c,z,k,T,old=source(s,m)
    d=ROOT/"layered"/m/"maps"/s
    r,=[q for q in json.loads((d/"sealed.json").read_text())if q["arm"]=="joint_11"]
    f=d/"joint_11.sgx"
    assert sha(f)==r["field"]
    report=Seal(STAGE,s,m)
    blob=f.read_bytes()
    p=decode(blob)
    report.put("same",blob,source=r["field"])
    n=len(old)
    g=torch.tensor(p,device="cuda")
    base=torch.tensor(old,device="cuda")
    delta=g.new_zeros(len(g),3)
    delta[n:]=g.new_tensor(neighbours(p,n))
    full=refit(g,base,c,z,k,T)
    sparse=refit(g,base,c,z,k,T,step=5)
    change=rgb_delta(full,2.)
    newonly=change.clone()
    newonly[:n]=0.
    anchor=g.new_zeros(len(g),1)
    anchor[n:]=1.
    proposals=dict(near=delta,mix=.6*delta,sensor=rgb_delta(full,0.,False),
                  robust=rgb_delta(full),joint=change,prior=rgb_delta(full,10.),
                  insert=delta*.55+.45*change,newonly=newonly,
                  shaded=rgb_delta(full,4.)*(.25+.75*anchor),
                  sparse=rgb_delta(sparse,2.)*.8,bounded=change.clamp(-.04,.04))
    for a,q in proposals.items():
        raw=recolor(blob,(g[:,11:]+q).cpu().numpy())
        assert np.array_equal(decode(raw)[:,:11],p[:,:11])
        report.put(a,raw,source=r["field"])
    report.finish(ARMS)


def check(s,m):
    score(STAGE,s,m,ARMS)
    panel=read(ROOT/STAGE/m/"results"/("panel_"+s+".csv"))[1:]
    old,=[q for q in read(ROOT/"layered"/m/"results"/("panel_"+s+".csv"))if q["arm"]=="joint_11"]
    assert panel[0]["sse"]==old["sse"]
    for q in panel:
        assert all(q[k]==old[k]for k in ("net","miss","close","distant","ok2","ok10","edge10","r3_hit","r7_hit","obj3_hit","obj7_hit"))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        {"build":build,"score":check}[sys.argv[1]](*sys.argv[2:])
    else:
        queue(STAGE,"v7_color",ARMS)
