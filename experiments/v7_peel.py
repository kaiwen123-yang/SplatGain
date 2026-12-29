"""Freeze writer-only competing near/rear hypotheses for real narrow-surface experiments."""
import json
import os
import sys
import torch
from experiments.v7_map import ROOT,setup,source,run,sha,atomic,emit,read
from experiments.v7_trace import SCENES
from splatgain.v5_wire import decode
from splatgain.v7_peel import observe

PROBES=SCENES+("1_desk","cables_1")
DEST=ROOT/"peel"


def initial(s,m="direct"):
    d=ROOT/"products"/m/"maps"/s
    rec,=[x for x in json.loads((d/"sealed.json").read_text())if x["arm"]=="protected"]
    p=d/"protected.sgx"
    assert sha(p)==rec["field"]
    return p.read_bytes(),rec["field"]


@torch.inference_mode()
def build(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.12)
    c,z,k,T,_=source(s,"direct")
    p,h=initial(s)
    g=torch.tensor(decode(p),device="cuda")
    rgb=torch.tensor(c,device="cuda").contiguous()
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    obs=observe(rgb,depth,k,T,g,maximum=14)
    assert obs.isfinite().all()
    out=DEST/s
    out.mkdir(exist_ok=True,parents=True)
    f=out/"observed.pt"
    torch.save(obs.half().cpu(),f)
    near,far,n,m,spread,error,front,peak,possible,known,p,missing,relief,delta=obs.unbind(-1)
    ask=known.bool()
    passes=ask&(p>.60)
    walls=ask&(p<.20)
    v=dict(scene=s,views=len(z),pixels=near.numel(),candidate=int(possible.sum()),known=int(ask.sum()),
        uncertain=int((ask&(~passes)&(~walls)).sum()),rear=int(passes.sum()),front=int(walls.sum()),
        missing=int((passes&(depth<.30)).sum()),against=int((passes&((depth-near).abs()<.03)).sum()),
        support=int((passes&((depth-far).abs()<.03)).sum()),initial=h,file=sha(f))
    atomic(out/"seal.json",v)
    print(s,v["known"],v["rear"],v["front"])


def load(s):
    f=DEST/s/"observed.pt"
    r=json.loads((f.parent/"seal.json").read_text())
    assert r["file"]==sha(f)
    return torch.load(f,weights_only=True,map_location="cuda").float()


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        build(sys.argv[1])
    else:
        jobs={s:(set(),"v7_peel",[s],[f"peel/{s}/seal.json",f"peel/{s}/observed.pt"])for s in PROBES}
        run("peel",jobs,3)
        emit.save("peel",[json.loads((DEST/s/"seal.json").read_text())for s in PROBES])
