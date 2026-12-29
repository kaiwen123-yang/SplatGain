"""End-to-end intervention on actual maps; no synthetic corruption in this stage."""
import os
import sys
import torch
from experiments.v7_map import ROOT,Seal,setup,queue,score,source
from experiments.v7_data import load
from experiments.v7_causes import models,ARMS
from experiments.v5_summary import verify_group

STAGE="causemap"
POLICY=tuple([*ARMS,"protect"])


@torch.inference_mode()
def build(s,m):
    setup()
    torch.cuda.set_per_process_memory_fraction(.14)
    b,labels=load(s,m,"real")
    assert not labels
    report=Seal(STAGE,s,m)
    assert torch.equal(b["g"],torch.tensor(source(s,m)[-1],device="cuda"))
    n=len(b["g"])
    for name,net,flag in models():
        for a,v in ([(name,flag),("protect","protect")] if name=="joint_11"else [(name,flag)]):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=net(b,v)
            f=out["field"]
            x=2.5*torch.tanh(out["x"]/2.5)
            assert (x[0]==0).all() and torch.isfinite(f).all()
            keep=f[n:,10]*255>.5
            g=torch.cat([f[:n],f[n:][keep]])
            posed=int((x.abs().amax(1)>1.e-6).sum())
            moved=int((f[:n]!=b["g"]).any(1).sum())
            if v=="fixed":
                assert not posed
            if v=="retain":
                assert not moved
            if v=="nobirth":
                assert len(g)==n
            votes=out["raw"][...,:4].argmax(-1)
            report.put(a,g,proposed=len(f)-n,added=len(g)-n,edited=moved,pose=posed,
                       mm=float(x[:,:3].norm(dim=1).mean()*20.),
                       **{f"vote{i}":int(((votes==i)&b["legal"]).sum())for i in range(4)})
            print(s,m,a,len(g),moved)
    report.finish(POLICY)


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        mode,s,m=sys.argv[1:]
        if mode=="build":
            build(s,m)
        else:
            score(STAGE,s,m,POLICY)
    else:
        verify_group(ROOT,"fit7",20)
        queue(STAGE,"v7_deliver",POLICY)
