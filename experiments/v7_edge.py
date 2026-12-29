"""Nonlearned footprint and source-boundary tests. On disk before all readout."""
import os
import sys
import torch
from experiments.v7_map import setup,source,score,queue,Seal,sha,V6
from splatgain.v6_budget import evidence
from splatgain.v7_rim import details,refine

STAGE="edge"
ARMS=("repeat","narrow","tiny","dense","strict","fringe","dark","reveal","strong","balanced","isotropic","rotate","cover","alone")
SCENES=("vista","vista_new","vista_b3","office","1_desk","cables_1","lap3")


@torch.inference_mode()
def build(s,m):
    import json
    from splatgain.v5_wire import decode
    setup()
    torch.cuda.set_per_process_memory_fraction(.15)
    out=Seal(STAGE,s,m)
    c,z,k,T,raw=source(s,m)
    d=V6/"agree"/m/"maps"/s
    row,=[r for r in json.loads((d/"sealed.json").read_text())if r["arm"]=="twice"]
    p=d/"twice.sgx"
    assert sha(p)==row["field"] and row["source"]==out.start
    g=torch.tensor(decode(p.read_bytes()),device="cuda")
    stat=evidence(g,z,k,T)
    extra,info,cand=details(c,z,k,T,cap=5200,voxel=1.6)
    pos,cross,clear,adj,span,color,count=info.unbind(-1)
    edge,empty=cand.unbind(-1)
    high=(pos>=3)&(clear==0)&(color<.12)
    def put(a,base,which=None,width=1.,amp=1.,iso=False):
        ext=extra[:0].clone()if which is None else extra[which].clone()
        ext[:,7:10]*=width
        ext[:,10]*=amp
        if iso:
            ext[:,7:9]=ext[:,7:9].prod(1,keepdim=True).sqrt()
        out.put(a,torch.cat([base,ext]),births=len(ext),changed=int((base[:,7:10]!=g[:,7:10]).any(1).sum()))
    out.put("repeat",p.read_bytes(),births=0,changed=0)
    put("narrow",g,edge>0)
    put("tiny",g,edge>0,.65)
    put("dense",g,pos>0)
    put("strict",g,high)
    put("fringe",g,(edge==0)&high)
    put("dark",g,pos>0,1.,.45)
    put("reveal",refine(g,stat,1.8),pos>0)
    put("strong",refine(g,stat,4.),pos>0)
    cut=refine(g,stat,1.5,.10)
    put("balanced",cut,pos>0)
    put("isotropic",cut,pos>0,iso=True)
    put("rotate",refine(g,stat,1.5,.10,1),pos>0)
    put("cover",cut,high)
    put("alone",cut)
    out.finish(ARMS)
    print(s,len(g),len(extra))


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        task,s,m=sys.argv[1:]
        if task=="build":
            build(s,m)
        else:
            score(STAGE,s,m,ARMS)
    else:
        queue(STAGE,"v7_edge",ARMS,scenes=SCENES,modes=("direct",),workers=5)
