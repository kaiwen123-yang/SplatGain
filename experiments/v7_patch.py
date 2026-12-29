"""Freeze the texture and parallax vetoes before measuring novel views."""
import sys
import os
import json
import torch
from experiments.v7_map import ROOT,source,setup,read,run,atomic,emit,sha
from experiments.v7_peel import PROBES,DEST,load
from experiments.v5_summary import verify_group
from splatgain.v7_patch import witness,trust

STORE=ROOT/"tracking_support"


def propose(s):
    setup()
    torch.cuda.set_per_process_memory_fraction(.125)
    c,z,k,T,_=source(s,"direct")
    rgb=torch.tensor(c,device="cuda").float().contiguous()/255.
    depth=torch.tensor(z.astype("f")/5000.,device="cuda")
    obs=load(s)
    signals=witness(rgb,depth,k,T,obs)
    assert torch.isfinite(signals).all()
    choice=(obs[...,9]>.5)&(obs[...,3]>=3)&(obs[...,2]>=2)&(obs[...,4]<.032)&(obs[...,10]>.72)
    protected,paint,open_ray=trust(signals.half().float())
    path=STORE/s
    path.mkdir(exist_ok=True,parents=True)
    file=path/"track.pt"
    active=(obs[...,9]>.5)
    v=signals[active].half().cpu()
    torch.save(v,file)
    r=dict(scene=s,source=sha(DEST/s/"seal.json"),file=sha(file),pixels=len(v),through=int(choice.sum()),
        patterns=int((protected&choice).sum()),bright=int((paint&choice).sum()),open=int((open_ray&choice).sum()),
        protected=int(((paint|protected)&choice).sum()),safe=int((open_ray&~paint&~protected&choice).sum()))
    atomic(path/"seal.json",r)
    print(s,r["through"],r["protected"],r["open"],r["safe"])


def stored(s,obs):
    file=STORE/s/"track.pt"
    rec=json.loads((file.parent/"seal.json").read_text())
    assert rec["source"]==sha(DEST/s/"seal.json")and rec["file"]==sha(file)
    t=torch.load(file,weights_only=True,map_location="cuda").float()
    complete=obs.new_zeros(*obs.shape[:-1],8)
    complete[obs[...,9]>.5]=t
    return complete


if __name__=="__main__":
    os.umask(0o077)
    if sys.argv[1:]:
        propose(sys.argv[1])
    else:
        verify_group(ROOT,"peel",6)
        tasks={s:(set(),"v7_patch",[s],[f"tracking_support/{s}/"+x for x in ("track.pt","seal.json")])for s in PROBES}
        run("tracking_support",tasks,2)
        emit.save("tracking_support",[json.loads((STORE/s/"seal.json").read_text())for s in PROBES])
