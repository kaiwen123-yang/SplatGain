"""Triangulate near-layer free space instead of following a measured background coordinate."""
import os
import sys
import json
import torch
from experiments.v7_map import ROOT,setup,queue,source,score,Seal,sha
from splatgain.v7_side import split,footprint
from splatgain.v5_wire import decode
from splatgain.v6_budget import evidence
from splatgain.v6_section import restrict

STAGE="side"
SCENES=("vista","vista_new","vista_b3","office","lap3","1_desk")
ARMS=("primary","issued","all","common","disjoint","strong","narrow","loose","old","birth",
      "fine","thin","fade","orthogonal","noactor","append","lift","safe")


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    c,z,k,T,seed=source(s,m)
    out=Seal(STAGE,s,m)
    d=ROOT/"veto"/m/"maps"/s
    items={q["arm"]:q for q in json.loads((d/"sealed.json").read_text())}
    def get(a):
        f=d/(a+".sgx")
        assert sha(f)==items[a]["field"]
        return f.read_bytes()
    init=get("without")
    full=get("joint_11")
    field=torch.tensor(decode(init),device="cuda")
    final=torch.tensor(decode(full),device="cuda")
    add,meta,rank,where,measured=split(c,z,k,T,cap=4800)
    near=meta[:,0]==3
    same=meta[:,2]>0
    strong=(meta[:,3]>=2)&(meta[:,3]>=meta[:,4])
    choices=dict(all=rank>0,common=same,disjoint=~same,strong=strong,narrow=near)
    print(s,len(add),int(near.sum()),int(same.sum()),int(strong.sum()))
    out.put("primary",full,samples=0,pixels=0)
    out.put("issued",init,samples=0,pixels=0)
    for a,keep in choices.items():
        mark=footprint(where,measured,keep)
        stats=evidence(field,mark,k,T)
        selected=add[keep]
        def put(name,g,points):
            out.put(name,torch.cat([g,points]),samples=len(points),pixels=int((mark>0).sum()))
        cut=restrict(field,stats,1.30)
        put(a,cut,selected)
        if a=="all":
            put("loose",restrict(field,stats,.42),selected)
            put("fine",restrict(field,stats,3.),selected)
            put("old",cut,selected[:0])
            put("birth",field,selected)
            thin=selected.clone()
            thin[:,7:10]*=.55
            put("thin",cut,thin)
            fade=cut.clone()
            fade[:,10]*=torch.exp(-stats[:,2]/(stats[:,0]+stats[:,2]+.5))
            put("fade",fade,selected)
            wrong=stats.clone()
            wrong[:,3:6]=stats[:,3:6].roll(1,1)
            wrong[:,6:9]=stats[:,6:9].roll(1,1)
            put("orthogonal",restrict(field,wrong,1.3),selected)
            old=field.new_tensor(seed)
            put("noactor",restrict(old,evidence(old,mark,k,T),1.30),selected)
            put("append",final,selected)
            put("lift",restrict(final,evidence(final,mark,k,T),.6),selected)
        if a=="narrow":
            put("safe",restrict(final,evidence(final,mark,k,T),.5),selected)
    out.finish(ARMS)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        queue(STAGE,"v7_side",ARMS,scenes=SCENES,modes=("direct",),workers=5)
